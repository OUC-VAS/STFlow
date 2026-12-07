import json
import os
from copy import deepcopy


import albumentations as A
import cv2
import numpy as np
import torch

import yaml
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from dataset.albu import IsotropicResize
from transformers import CLIPImageProcessor


# CLIP ViT-L/14@336：336/14 = 24，24×24 = 576 patch
CLIP_INPUT_SIZE = 336
COMPONENT_GRID = 24
COMPONENT_NAMES = ("eye", "nose", "mouth", "skin")


class DeepfakeVideoDataset(Dataset):
    def __init__(
            self,
            config=None,
            mode='train',
            clip_vision_encoder_name='openai/clip-vit-base-patch32'
        ):
        super(DeepfakeVideoDataset, self).__init__()

        self.config = config
        self.mode = mode  # train
        self.compression = config['compression']  # c23
        self.frame_num = config['frame_num'][mode]  # 8

        # mask_v2: 24x24 hull masks (frames/frac/mask/valid), one npz per video.
        self.mask_v2_dir = config.get(
            'mask_v2_dir',
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'mask_v2')
        )
        self._loc_cache = {}

        # CLIP image processor
        self.image_processor = CLIPImageProcessor.from_pretrained(clip_vision_encoder_name)

        # Dataset dictionary
        self.image_list = []
        self.label_list = []

        if mode == 'train':
            dataset_list = config['train_dataset']  # FaceForensics++
            print("dataset_list: ", dataset_list)
            # Training data should be collected together for training
            image_list, label_list = [], []
            for one_data in dataset_list:  # dataset_list=[FaceForensics++]  one_data=FaceForensics++
                tmp_image, tmp_label = self.collect_img_and_label_for_one_dataset(one_data)
                image_list.extend(tmp_image)
                label_list.extend(tmp_label)
        elif mode == 'val':
            dataset_list = config['val_dataset']  # FaceForensics++
            print("dataset_list: ", dataset_list)
            # Validation data should be collected together for validation
            image_list, label_list = [], []
            for one_data in dataset_list:
                tmp_image, tmp_label = self.collect_img_and_label_for_one_dataset(one_data)
                image_list.extend(tmp_image)
                label_list.extend(tmp_label)
        elif mode == 'test':
            dataset_list = config['test_dataset']
            # Test dataset should be evaluated separately. So collect only one dataset each time
            image_list, label_list = [], []
            for one_data in dataset_list:
                tmp_image, tmp_label = self.collect_img_and_label_for_one_dataset(one_data)
                image_list.extend(tmp_image)
                label_list.extend(tmp_label)
        else:
            raise NotImplementedError('Only train and test modes are supported.')

        assert len(image_list) != 0 and len(label_list) != 0, f"Collect nothing for {mode} mode!"
        self.image_list, self.label_list = image_list, label_list

        # Create a dictionary containing the image and label lists
        self.data_dict = {
            'image': self.image_list,
            'label': self.label_list,
        }
        # print("image_list: ", image_list)
        # print("label_list: ", label_list)
        print("len(image_list): ", len(image_list))

        self.transform = self.init_data_aug_method()

    # data augmentation
    def init_data_aug_method(self):
        # ReplayCompose Record the random parameters of the first frame and ensure that the 8-frame data augmentation operations are consistent within a single sample.
        trans = A.ReplayCompose([
            A.HorizontalFlip(p=self.config['data_aug']['flip_prob']),

            A.Rotate(limit=self.config['data_aug']['rotate_limit'], p=self.config['data_aug']['rotate_prob']),

            A.GaussianBlur(blur_limit=self.config['data_aug']['blur_limit'], p=self.config['data_aug']['blur_prob']),

            A.OneOf([
                IsotropicResize(max_side=self.config['resolution'],
                                interpolation_down=cv2.INTER_AREA,
                                interpolation_up=cv2.INTER_CUBIC),
                IsotropicResize(max_side=self.config['resolution'],
                                interpolation_down=cv2.INTER_AREA,
                                interpolation_up=cv2.INTER_LINEAR),
                IsotropicResize(max_side=self.config['resolution'],
                                interpolation_down=cv2.INTER_LINEAR,
                                interpolation_up=cv2.INTER_LINEAR),
            ], p=1),

            A.OneOf([
                A.RandomBrightnessContrast(brightness_limit=self.config['data_aug']['brightness_limit'],
                                           contrast_limit=self.config['data_aug']['contrast_limit']),
                A.FancyPCA(),
                A.HueSaturationValue()
            ], p=0.5),

            A.ImageCompression(
                quality_lower=self.config['data_aug']['quality_lower'],
                quality_upper=self.config['data_aug']['quality_upper'],
            p=0.5)
        ],
            keypoint_params=A.KeypointParams(format='xy') if self.config['with_landmark'] else None
        )
        return trans

    def collect_img_and_label_for_one_dataset(self, dataset_name: str):
        """
        Args:
        dataset_name (str)

        Returns:
        frame_path_list (list[str]): Full paths of all sampled frames, expanded in sample-window order.
        label_list (list[int]): Label list (0/1) with the same length as frame_path_list,
                                where all frames within the same window share the same label.
        """
        # Initialize the label and frame path lists
        frame_path_list = []
        label_list = []

        # Try to get the dataset information from the JSON file
        try:
            with open(os.path.join(self.config['dataset_json_folder'], dataset_name + '.json'), 'r') as f:
                dataset_info = json.load(f)
        except Exception as e:
            print(e)
            raise ValueError(f'dataset {dataset_name} not exist!')

        # If JSON file exists, do the following data collection
        # FIXME: ugly, need to be modified here.
        cp = None
        if dataset_name == 'FaceForensics++_c40':
            dataset_name = 'FaceForensics++'
            cp = 'c40'
        elif dataset_name == 'FF-DF_c40':
            dataset_name = 'FF-DF'
            cp = 'c40'
        elif dataset_name == 'FF-F2F_c40':
            dataset_name = 'FF-F2F'
            cp = 'c40'
        elif dataset_name == 'FF-FS_c40':
            dataset_name = 'FF-FS'
            cp = 'c40'
        elif dataset_name == 'FF-NT_c40':
            dataset_name = 'FF-NT'
            cp = 'c40'


        # Get the information for the current dataset
        for label in dataset_info[dataset_name]:  # 'FF-real' 'FF-DF' 'FF-FS' 'FF-F2F' 'FF-NT'

            sub_dataset_info = dataset_info[dataset_name][label][self.mode]  # delete 'FF-real'、train

            if cp == None and dataset_name in ['FF-DF', 'FF-F2F', 'FF-FS', 'FF-NT', 'FaceForensics++',
                                               'DeepFakeDetection', 'FaceShifter']:
                sub_dataset_info = sub_dataset_info[self.compression]  # delete c23
                # print("sub_dataset_info: ", sub_dataset_info)
            elif cp == 'c40' and dataset_name in ['FF-DF', 'FF-F2F', 'FF-FS', 'FF-NT', 'FaceForensics++',
                                                  'DeepFakeDetection', 'FaceShifter']:
                sub_dataset_info = sub_dataset_info['c40']

            # Iterate over the videos in the dataset
            # video_name: '001' video_info:{"label": "FF-real", "frames": ["path"]}
            for video_name, video_info in sub_dataset_info.items():
                # print("video_name: ", video_name)
                # print("video_info: ", video_info)

                # Get the label and frame paths for the current video
                if video_info['label'] not in self.config['label_dict']:
                    raise  ValueError(f'Label {video_info["label"]} is not found in the configuration file.')
                label = self.config['label_dict'][video_info['label']]  # 0/1
                frame_paths = video_info['frames']
                # print("frame_paths: ", frame_paths)

                # Get the folder path of the video
                if len(frame_paths) > 0:
                    video_folder = os.path.dirname(frame_paths[0])

                    # Get all frame files in the folder and sort them by filename
                    all_frame_files = [f for f in os.listdir(video_folder) if f.endswith('.png') or f.endswith('.jpg')]
                    all_frame_files.sort(key=lambda x: int(os.path.splitext(x)[0]))
                    total_available_frames = len(all_frame_files)

                    # Sliding window sampling
                    hop = self.config.get('hop', self.frame_num)


                    start_frame = 0
                    while start_frame + self.frame_num <= total_available_frames:
                        end_frame = start_frame + self.frame_num
                        selected_frame_files = all_frame_files[start_frame:end_frame]

                        selected_frames = [os.path.join(video_folder, f) for f in selected_frame_files]

                        label_list.extend([label] * len(selected_frames))
                        frame_path_list.extend(selected_frames)

                        start_frame += hop
                else:
                    print(f"⚠️  Video {video_name}: No frames found in folder, using JSON paths")
                    label_list.extend([label] * len(frame_paths))
                    frame_path_list.extend(frame_paths)

        return frame_path_list, label_list

    def load_rgb(self, file_path):
        """
        Load an RGB image from a file path and resize it to a specified resolution.

        Args:
            file_path: A string indicating the path to the image file.

        Returns:
            An Image object containing the loaded and resized image.

        Raises:
            ValueError: If the loaded image is None.
        """
        assert os.path.exists(file_path), f"{file_path} does not exist"

        img = cv2.imread(file_path)
        if img is None:
            raise ValueError('Loaded image is None: {}'.format(file_path))

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        return Image.fromarray(np.array(img, dtype=np.uint8))

    def data_aug(self, img, landmark=None, masks=None, replay_params=None):
        """
        Apply data augmentation to an image, landmark, and masks.

        Args:
            img: image
            masks: [eye, nose, mouth, skin, mask_v2]
            replay_params: The random parameters recorded in the first frame, and the same set of enhancements is replayed in subsequent frames.

        Returns:
            (augmented_img, augmented_masks, new_replay_params)
        """
        # Create a dictionary of arguments
        kwargs = {'image': img}

        # Check if the landmark and mask are not None
        if landmark is not None:
            kwargs['keypoints'] = landmark
            kwargs['keypoint_params'] = A.KeypointParams(format='xy')
        if masks is not None:
            kwargs['masks'] = masks

        # Apply data augmentation
        if replay_params is not None:
            transformed = A.ReplayCompose.replay(replay_params, **kwargs)
            new_replay_params = replay_params
        else:
            transformed = self.transform(**kwargs)
            new_replay_params = transformed.get('replay')


        # Get the augmented image, landmark, and mask
        augmented_img = transformed['image']
        augmented_landmark = transformed.get('keypoints')
        augmented_masks = transformed.get('masks')

        # Convert the augmented landmark to a numpy array
        if augmented_landmark is not None:
            augmented_landmark = np.array(augmented_landmark)

        # return augmented_img, augmented_landmark, augmented_masks
        return augmented_img, augmented_masks, new_replay_params

    def __len__(self):
        """
        Return the total number of videos in the dataset
        """
        return len(self.image_list)  // self.frame_num

    # component ----------------------------------------------------------------
    def _mask_path_for(self, frame_path):
        '''
        Args:
            frame_path: The path of one frame of image

        Returns:
            The JSON path of the 2D-FAN component mask corresponding to this frame
        '''
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        rel_path = frame_path.split("FaceForensics++/")[-1]
        safe_name = rel_path.replace("/", "_").replace("\\", "_").rsplit(".", 1)[0]
        return os.path.join(project_root, 'data/2D-FAN/component_masks', f'{safe_name}_mask.json')

    def _load_component_grids(self, frame_path):
        '''
        Args:
            frame_path: Path of one frame image

        Returns:
            {eye: (24,24) bool, nose: ...} , mouth: ... , skin: ... }
        '''
        mask_path = self._mask_path_for(frame_path)
        if not os.path.exists(mask_path):
            return None
        with open(mask_path) as f:
            mask_data = json.load(f)
        return {
            name: np.array(mask_data["masks"][name], dtype=bool).reshape(COMPONENT_GRID, COMPONENT_GRID)
            for name in COMPONENT_NAMES
        }

    def _load_component_masks(self, frame_path):
        grids = self._load_component_grids(frame_path)
        if grids is None:
            return None
        return {name: np.where(grid.reshape(-1))[0] for name, grid in grids.items()}


    # mask_v2 ----------------------------------------------------------------
    def _loc_npz_for(self, frame_path):
        """
        The path of the npz file for mask_v2,
        only returns for the frames of the forged images.
        """
        if 'manipulated_sequences/' not in frame_path:
            return None
        rel = frame_path.split('manipulated_sequences/')[-1]
        parts = rel.replace('\\', '/').split('/')
        # <method>/c23/frames/<video_id>/<frame>.png
        if len(parts) < 4:
            return None
        method, video_id = parts[0], parts[3]

        nested = os.path.join(self.mask_v2_dir, method, 'npz', video_id + '.npz')
        flat = os.path.join(self.mask_v2_dir, method, video_id + '.npz')
        return nested if os.path.exists(nested) else flat

    def _load_loc_npz(self, npz_path):
        """Load and cache one video's mask_v2 npz."""
        if npz_path not in self._loc_cache:
            if not os.path.exists(npz_path):
                self._loc_cache[npz_path] = None
            else:
                z = np.load(npz_path, allow_pickle=True)
                self._loc_cache[npz_path] = {
                    'frames': [str(x) for x in z['frames']],
                    'frac': z['frac'].astype(np.float32),
                    'mask': z['mask'].astype(np.uint8),
                    'valid': z['valid'].astype(np.uint8),
                }
        return self._loc_cache[npz_path]

    def _load_loc_grid(self, frame_path):
        """One frame's (frac24 [0,1], mask24 {0,1}, valid) or None."""
        npz_path = self._loc_npz_for(frame_path)
        if npz_path is None:
            return None
        data = self._load_loc_npz(npz_path)
        if data is None:
            return None
        name = os.path.basename(frame_path)
        try:
            idx = data['frames'].index(name)
        except ValueError:
            return None
        return data['frac'][idx], data['mask'][idx], int(data['valid'][idx])

    def _loc_map_from_grid(self, frac_grid, hw):
        """24x24 soft grid -> HxW uint8 map (same nearest mapping as component masks)."""
        h, w = hw
        rows = np.minimum((np.arange(h) * COMPONENT_GRID) // h, COMPONENT_GRID - 1)
        cols = np.minimum((np.arange(w) * COMPONENT_GRID) // w, COMPONENT_GRID - 1)
        return (frac_grid[np.ix_(rows, cols)] * 255.0).astype(np.uint8)

    def _loc_grid_from_augmented(self, loc_map):
        """
        Augmented HxW uint8 loc map -> 24x24 soft coverage on the CLIP 336 grid.
        Uses the same area-overlap geometry as _mask_indices_from_augmented,
        but keeps the coverage value instead of thresholding it.
        """
        h, w = loc_map.shape[:2]
        scale = CLIP_INPUT_SIZE / min(h, w)
        y0 = (int(round(h * scale)) - CLIP_INPUT_SIZE) // 2
        x0 = (int(round(w * scale)) - CLIP_INPUT_SIZE) // 2
        offs = np.arange(COMPONENT_GRID + 1) * (CLIP_INPUT_SIZE / COMPONENT_GRID)
        wy = self._overlap_weights((y0 + offs) / scale, h)
        wx = self._overlap_weights((x0 + offs) / scale, w)
        total = np.maximum(wy.sum(1)[:, None] * wx.sum(1)[None, :], 1e-6)
        cover = (wy @ (loc_map.astype(np.float32) / 255.0) @ wx.T) / total
        return np.clip(cover, 0.0, 1.0).astype(np.float32)

    def _mask_maps_from_grids(self, grids, hw):
        """Expand 24x24 component grids into four same-size binary maps (eye/nose/mouth/skin) for synchronized augmentation."""
        h, w = hw
        # Match the 2D-FAN patch convention; explicit indexing avoids cv2.resize's +/-1 cell offset.
        rows = np.minimum((np.arange(h) * COMPONENT_GRID) // h, COMPONENT_GRID - 1)
        cols = np.minimum((np.arange(w) * COMPONENT_GRID) // w, COMPONENT_GRID - 1)
        return [(grids[name][np.ix_(rows, cols)].astype(np.uint8) * 255) for name in COMPONENT_NAMES]

    @staticmethod
    def _overlap_weights(edges, n):
        """Return (24, n) area-overlap weights so patch boundaries split pixels proportionally."""
        edges = np.clip(np.asarray(edges, np.float64), 0, n)
        p = np.arange(n)[None, :]
        lo = np.maximum(edges[:-1, None], p)
        hi = np.minimum(edges[1:, None], p + 1.0)
        return np.clip(hi - lo, 0, None)

    def _mask_indices_from_augmented(self, mask_maps, thr=0.3):
        """Map augmented component masks back to 24x24 CLIP patch indices.
        Area overlap replicates CLIP resize/center crop; coverage > thr is a hit."""
        h, w = mask_maps[0].shape[:2]
        scale = CLIP_INPUT_SIZE / min(h, w)                       # augmented image -> CLIP input scale
        y0 = (int(round(h * scale)) - CLIP_INPUT_SIZE) // 2       # center-crop offset on the resized image
        x0 = (int(round(w * scale)) - CLIP_INPUT_SIZE) // 2
        # Map CLIP patch boundaries back to the augmented image.
        offs = np.arange(COMPONENT_GRID + 1) * (CLIP_INPUT_SIZE / COMPONENT_GRID)
        wy = self._overlap_weights((y0 + offs) / scale, h)        # (24, h)
        wx = self._overlap_weights((x0 + offs) / scale, w)        # (24, w)
        total = np.maximum(wy.sum(1)[:, None] * wx.sum(1)[None, :], 1e-6)   # total area of each patch

        indices = {}
        for name, mask_map in zip(COMPONENT_NAMES, mask_maps):
            cover = (wy @ (mask_map > 0).astype(np.float32) @ wx.T) / total
            indices[name] = np.where((cover > thr).reshape(-1))[0]
        return indices

    def __getitem__(self, idx):

        # Calculate the index of the starting frame of this video
        start_idx = idx * self.frame_num
        end_idx = start_idx + self.frame_num

        # Get the list of frame paths for this video
        frame_paths = self.image_list[start_idx:end_idx]
        label = self.label_list[start_idx]
        video_id = frame_paths[0]

        # Load component mask grid frame by frame (24×24 bool)
        # It must be done before enhancement, the mask needs to undergo geometric transformation along with the image
        if self.mode in ('train', 'val'):
            grids = [self._load_component_grids(fp) for fp in frame_paths]
            fallback = next((g for g in grids if g is not None), None)
            if fallback is None:
                raise RuntimeError(f'No component mask found for sample: {video_id}')
            grids = [g if g is not None else fallback for g in grids]
        else:
            grids = [None] * len(frame_paths)

        # mask_v2
        if self.mode in ('train', 'val'):
            loc_grids = [self._load_loc_grid(fp) for fp in frame_paths]
        else:
            loc_grids = [None] * len(frame_paths)

        # Load and process each frame
        frames = []
        masks = []
        replay_params = None  # Used to store the enhanced parameters of the first frame

        for frame_idx, frame_path in enumerate(frame_paths):
            # Load the image
            try:
                image = self.load_rgb(frame_path)
            except Exception as e:
                # Skip this image and return the first one
                print(f"Error loading image at index {idx}: {e}")
                return self.__getitem__(0)

            # Apply data augmentation
            if self.mode == 'train' and self.config['use_data_augmentation']:
                image_np = np.array(image)

                mask_maps = self._mask_maps_from_grids(grids[frame_idx], image_np.shape[:2])
                loc = loc_grids[frame_idx]
                if loc is not None:
                    loc_frac, loc_mask, loc_valid = loc
                    loc_map = self._loc_map_from_grid(loc_frac, image_np.shape[:2])
                else:
                    # real: No mask file is provided, so a target of all zeros is given, but valid=1. This is to enable M_loc to output 0 on the real data.
                    # fake: If the mask is missing, valid=0 and it will be skipped.
                    loc_valid = 1 if label == 0 else 0
                    loc_map = np.zeros(image_np.shape[:2], np.uint8)
                # The 5th image = mask_v2 soft coverage rate, and it is part of the same set of enhancements as the 4 component images.
                image_trans_np, masks_trans, replay_params = self.data_aug(
                    image_np, masks=mask_maps + [loc_map], replay_params=replay_params)
                image = Image.fromarray(image_trans_np)

                frame_mask = self._mask_indices_from_augmented(masks_trans[:4])
                if loc_valid:
                    frame_mask['loc_frac'] = self._loc_grid_from_augmented(masks_trans[4])
                    frame_mask['loc_mask'] = (frame_mask['loc_frac'] > 0.1).astype(np.uint8)
                    frame_mask['loc_valid'] = 1
                else:
                    frame_mask['loc_frac'] = np.zeros((COMPONENT_GRID, COMPONENT_GRID), np.float32)
                    frame_mask['loc_mask'] = np.zeros((COMPONENT_GRID, COMPONENT_GRID), np.uint8)
                    frame_mask['loc_valid'] = 0
                masks.append(frame_mask)
            else:
                image = deepcopy(image)
                if grids[frame_idx] is not None:
                    frame_mask = {name: np.where(grid.reshape(-1))[0]
                                  for name, grid in grids[frame_idx].items()}
                    loc = loc_grids[frame_idx]
                    if loc is not None:
                        loc_frac, loc_mask, loc_valid = loc
                        frame_mask['loc_frac'] = loc_frac.astype(np.float32)
                        frame_mask['loc_mask'] = loc_mask.astype(np.uint8)
                        frame_mask['loc_valid'] = int(loc_valid)
                    else:
                        frame_mask['loc_frac'] = np.zeros((COMPONENT_GRID, COMPONENT_GRID), np.float32)
                        frame_mask['loc_mask'] = np.zeros((COMPONENT_GRID, COMPONENT_GRID), np.uint8)
                        frame_mask['loc_valid'] = 1 if label == 0 else 0
                    masks.append(frame_mask)

            inputs = self.image_processor(images=image, return_tensors="pt")
            image_tensor = inputs['pixel_values'][0]

            # Append to frames
            frames.append(image_tensor)

        # Stack frames: [32, 3, H, W]
        video_tensor = torch.stack(frames, dim=0)

        # Convert label to tensor
        label_tensor = torch.tensor(label, dtype=torch.long)

        return video_tensor, label_tensor, video_id, (masks if self.mode in ('train', 'val') else None)


def deepfake_collate(batch):
    videos = torch.stack([s[0] for s in batch])
    labels = torch.stack([s[1] for s in batch])
    video_ids = [s[2] for s in batch]
    if batch[0][3] is None:
        masks = None
    else:
        masks = [m for s in batch for m in s[3]]
    return videos, labels, video_ids, masks


def get_dataloader(
        dataset, batch_size=8, num_workers=1,
        shuffle=True,
        drop_last=True,
        pin_memory=True
    ):
    """
    Create a DataLoader for video processing

    Args:
        dataset: DeepfakeVideoDataset instance
        batch_size: Number of videos in each batch (default 8)
        num_workers: Number of data loading threads
        shuffle: Whether to shuffle the data
        drop_last: Whether to discard the last incomplete batch
        pin_memory: Whether to lock the memory (for accelerating GPU transfer)

    Returns:
        DataLoader: Supports retrieving data of size [batch_size, 32, 3, H, W] each time.
    """
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        drop_last=drop_last,
        pin_memory=pin_memory,
        persistent_workers=True if num_workers > 0 else False,
        collate_fn=deepfake_collate,
    )

    print(f" DataLoader creat ok!")
    print(f"   - Batch size: {batch_size}")
    print(f"   - Frames per video: {dataset.frame_num}")
    print(f"   - Total videos: {len(dataset)}")
    print(f"   - Total batches: {len(dataloader)}")

    return dataloader

