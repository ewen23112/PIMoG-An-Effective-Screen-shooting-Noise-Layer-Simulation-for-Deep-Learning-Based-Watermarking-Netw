"""
Image Preprocessing Script for PIMoG Watermarking Network

This script generates concatenated images by combining original images with their masks.
The output format: [original_image | mask_image] (horizontally concatenated)

Usage:
    python preprocess_images.py --image_dir <path_to_images> --mask_dir <path_to_masks> \
                                --output_dir <path_to_output> --image_size <size>
    
    For generating masks from scratch (without existing mask files):
    python preprocess_images.py --image_dir <path_to_images> --output_dir <path_to_output> \
                                --image_size <size> --generate_mask
"""

import os
import argparse
import cv2
import numpy as np
from PIL import Image


def generate_random_mask(image_size, seed=None):
    """
    Generate a random binary mask for watermark embedding.
    
    Args:
        image_size: Size of the square image (height = width = image_size)
        seed: Random seed for reproducibility
    
    Returns:
        A binary mask of shape (image_size, image_size, 3)
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Generate random binary pattern (similar to the watermark message)
    mask = np.random.randint(0, 2, size=(image_size, image_size, 3), dtype=np.uint8) * 255
    return mask


def generate_checkerboard_mask(image_size, block_size=8):
    """
    Generate a checkerboard pattern mask.
    
    Args:
        image_size: Size of the square image
        block_size: Size of each checkerboard block
    
    Returns:
        A checkerboard mask of shape (image_size, image_size, 3)
    """
    mask = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    for i in range(0, image_size, block_size):
        for j in range(0, image_size, block_size):
            if ((i // block_size) + (j // block_size)) % 2 == 0:
                mask[i:i+block_size, j:j+block_size] = 255
    return mask


def resize_image(img, target_size):
    """
    Resize image to target size while maintaining aspect ratio.
    
    Args:
        img: Input image (numpy array)
        target_size: Target size for both height and width
    
    Returns:
        Resized image of shape (target_size, target_size, channels)
    """
    h, w = img.shape[:2]
    
    # Resize using cv2.INTER_AREA for better quality when downsizing
    img_resized = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_AREA)
    
    # Ensure 3 channels
    if len(img_resized.shape) == 2:
        img_resized = cv2.cvtColor(img_resized, cv2.COLOR_GRAY2BGR)
    elif img_resized.shape[2] == 4:
        img_resized = cv2.cvtColor(img_resized, cv2.COLOR_BGRA2BGR)
    
    return img_resized


def concatenate_image_and_mask(img, mask, axis='horizontal'):
    """
    Concatenate image and mask side by side.
    
    Args:
        img: Original image (numpy array)
        mask: Mask image (numpy array, same size as img)
        axis: 'horizontal' or 'vertical'
    
    Returns:
        Concatenated image
    """
    if axis == 'horizontal':
        concatenated = np.hstack([img, mask])
    else:
        concatenated = np.vstack([img, mask])
    
    return concatenated


def process_single_image(image_path, output_path, image_size=128, 
                         mask_path=None, mask_type='random', seed=None):
    """
    Process a single image: resize, generate/load mask, and concatenate.
    
    Args:
        image_path: Path to input image
        output_path: Path to save output concatenated image
        image_size: Target size for resizing
        mask_path: Path to existing mask image (optional)
        mask_type: Type of mask to generate if mask_path is None ('random' or 'checkerboard')
        seed: Random seed for mask generation
    """
    # Read and resize image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Warning: Cannot read image {image_path}, skipping...")
        return False
    
    img_resized = resize_image(img, image_size)
    
    # Load or generate mask
    if mask_path is not None and os.path.exists(mask_path):
        mask = cv2.imread(mask_path)
        if mask is not None:
            mask = resize_image(mask, image_size)
        else:
            print(f"Warning: Cannot read mask {mask_path}, generating random mask...")
            mask = generate_random_mask(image_size, seed)
    else:
        if mask_type == 'random':
            mask = generate_random_mask(image_size, seed)
        elif mask_type == 'checkerboard':
            mask = generate_checkerboard_mask(image_size)
        else:
            raise ValueError(f"Unknown mask type: {mask_type}")
    
    # Concatenate image and mask
    concatenated = concatenate_image_and_mask(img_resized, mask, axis='horizontal')
    
    # Save result
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    cv2.imwrite(output_path, concatenated)
    
    return True


def process_directory(image_dir, output_dir, image_size=128,
                      mask_dir=None, mask_type='random', recursive=False):
    """
    Process all images in a directory.
    
    Args:
        image_dir: Directory containing input images
        output_dir: Directory to save output images
        image_size: Target size for resizing
        mask_dir: Directory containing mask images (optional, should match image filenames)
        mask_type: Type of mask to generate if mask_dir is None
        recursive: Whether to process subdirectories recursively
    """
    # Get list of image files
    supported_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
    image_files = []
    
    if recursive:
        for root, dirs, files in os.walk(image_dir):
            for file in files:
                if any(file.lower().endswith(ext) for ext in supported_extensions):
                    image_files.append(os.path.join(root, file))
    else:
        for file in os.listdir(image_dir):
            if any(file.lower().endswith(ext) for ext in supported_extensions):
                image_files.append(os.path.join(image_dir, file))
    
    print(f"Found {len(image_files)} images to process")
    
    # Process each image
    success_count = 0
    for idx, image_path in enumerate(image_files):
        filename = os.path.basename(image_path)
        
        # Determine mask path if mask_dir is provided
        mask_path = None
        if mask_dir is not None:
            mask_path = os.path.join(mask_dir, filename)
            if not os.path.exists(mask_path):
                # Try common mask naming conventions
                name, ext = os.path.splitext(filename)
                for mask_suffix in ['_mask', '_m', '_gt']:
                    alt_mask_path = os.path.join(mask_dir, f"{name}{mask_suffix}{ext}")
                    if os.path.exists(alt_mask_path):
                        mask_path = alt_mask_path
                        break
        
        # Determine output path (preserve directory structure if recursive)
        if recursive:
            rel_path = os.path.relpath(image_path, image_dir)
            output_path = os.path.join(output_dir, rel_path)
        else:
            output_path = os.path.join(output_dir, filename)
        
        # Process image
        if process_single_image(image_path, output_path, image_size, mask_path, mask_type):
            success_count += 1
            if (idx + 1) % 10 == 0 or idx == len(image_files) - 1:
                print(f"Processed {idx + 1}/{len(image_files)} images")
    
    print(f"\nProcessing complete: {success_count}/{len(image_files)} images successfully processed")
    print(f"Output saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Preprocess images for PIMoG watermarking network',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process images with random masks (most common use case)
  python preprocess_images.py --image_dir Datasets/images/ --output_dir Datasets/COCOMask/train/train_class/
  
  # Process images with specific size
  python preprocess_images.py --image_dir Datasets/images/ --output_dir output/ --image_size 256
  
  # Process images with existing masks
  python preprocess_images.py --image_dir images/ --mask_dir masks/ --output_dir output/
  
  # Use checkerboard mask pattern
  python preprocess_images.py --image_dir images/ --output_dir output/ --mask_type checkerboard
  
  # Process recursively (include subdirectories)
  python preprocess_images.py --image_dir images/ --output_dir output/ --recursive
        """
    )
    
    parser.add_argument('--image_dir', type=str, required=True,
                        help='Directory containing input images')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save preprocessed images')
    parser.add_argument('--mask_dir', type=str, default=None,
                        help='Directory containing mask images (optional)')
    parser.add_argument('--image_size', type=int, default=128,
                        help='Target image size (default: 128)')
    parser.add_argument('--mask_type', type=str, default='random',
                        choices=['random', 'checkerboard'],
                        help='Type of mask to generate when mask_dir is not provided')
    parser.add_argument('--recursive', action='store_true',
                        help='Process subdirectories recursively')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for mask generation (for reproducibility)')
    
    args = parser.parse_args()
    
    # Validate input directory
    if not os.path.exists(args.image_dir):
        print(f"Error: Image directory does not exist: {args.image_dir}")
        return
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=" * 60)
    print("PIMoG Image Preprocessing")
    print("=" * 60)
    print(f"Input directory:  {args.image_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Image size:       {args.image_size}x{args.image_size}")
    print(f"Mask type:        {args.mask_type}")
    if args.mask_dir:
        print(f"Mask directory:   {args.mask_dir}")
    if args.recursive:
        print(f"Recursive:        Yes")
    if args.seed is not None:
        print(f"Random seed:      {args.seed}")
    print("=" * 60)
    
    process_directory(
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        image_size=args.image_size,
        mask_dir=args.mask_dir,
        mask_type=args.mask_type,
        recursive=args.recursive
    )


if __name__ == '__main__':
    main()
