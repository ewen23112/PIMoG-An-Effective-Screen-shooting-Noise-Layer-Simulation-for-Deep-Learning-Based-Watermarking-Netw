# MM22_PIMoG
This is the code for paper: ``PIMoG : An Effective Screen-shooting Noise-Layer Simulation for Deep-Learning-Based Watermarking Network. .Fang, Han, et al. Proceedings of the 30th ACM International Conference on Multimedia. 2022.

## Dataset Preparation

Before training, you need to preprocess your images by concatenating them with mask images. The training data should be formatted as `[original_image | mask_image]` (horizontally concatenated), where each half has size `image_size x image_size`.

### Using the Preprocessing Script

We provide a preprocessing script `preprocess_images.py` to automatically generate the required format:

```bash
# Basic usage: process images with random masks
python preprocess_images.py --image_dir <path_to_images> --output_dir <path_to_output> --image_size 128

# Example: Process images in Datasets/images/ and save to training directory
python preprocess_images.py --image_dir Datasets/images/ --output_dir Datasets/COCOMask/train/train_class/ --image_size 128

# With existing mask files
python preprocess_images.py --image_dir images/ --mask_dir masks/ --output_dir output/

# Use checkerboard mask pattern instead of random
python preprocess_images.py --image_dir images/ --output_dir output/ --mask_type checkerboard

# For reproducible results (fixed random seed)
python preprocess_images.py --image_dir images/ --output_dir output/ --seed 42

# Process subdirectories recursively
python preprocess_images.py --image_dir images/ --output_dir output/ --recursive
```

**Script Options:**
- `--image_dir`: Directory containing input images (required)
- `--output_dir`: Directory to save preprocessed images (required)
- `--mask_dir`: Directory containing existing mask images (optional)
- `--image_size`: Target image size, default is 128
- `--mask_type`: Type of mask to generate ('random' or 'checkerboard'), default is 'random'
- `--recursive`: Process subdirectories recursively
- `--seed`: Random seed for reproducibility

### Output Format

The script generates images with format: `[original_image | mask_image]` where:
- Left half: Original image resized to `image_size x image_size`
- Right half: Binary mask (random or checkerboard pattern) of same size
- Total output size: `(image_size) x (2 * image_size)`

This format matches the expected input of `data_loader.py` which splits the concatenated image during loading.

# To train the network 
python main.py --dataset train_mask --mode train_mask --image_dir '.../' --image_val_dir '.../'

PS: Before training, pls generate the training dataset like the examples shown in the 'Datasets/COCOMask/train/train_class/'

# To use the pre-trained model to embed watermark
python main.py --dataset test_embedding --mode test_embedding --image_dir '.../'  --embedding_epoch 99 --distortion ScreenShooting

# To test the accuracy of the network
python main.py --dataset test_accuracy --mode test_accuracy --image_dir '.../' --image_val_dir '.../' --embedding_epoch 99 --distortion ScreenShooting

PS: After screen shooting process, please first utilize the ``PespectiveTransformation.m'' to make a perspective correction. Besides, when capturing the watermarked image, enlarge it and make it occupying at least 1 / 4 of the screen for better performance.

# Example:

python main.py --dataset test_embedding --mode test_embedding --image_dir 'Datasets/images/'  --embedding_epoch 99 --distortion ScreenShooting

python main.py --dataset test_accuracy --mode test_accuracy --image_dir 'Datasets/Recover/capture/' --image_val_dir 'Datasets/Recover/capture/' --embedding_epoch 99 --distortion ScreenShooting
