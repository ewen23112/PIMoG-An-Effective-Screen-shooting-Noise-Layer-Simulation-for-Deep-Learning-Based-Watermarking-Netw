#!/usr/bin/env python3
"""
Generate a complete training dataset from existing images.
This script:
1. Collects all available images from multiple sources
2. Generates synthetic masks for each image
3. Creates train/val splits
4. Outputs preprocessed image+mask pairs ready for training
"""

import os
import argparse
import random
import shutil
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np


def collect_images(source_dirs):
    """Collect all images from source directories."""
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    all_images = []
    
    for src_dir in source_dirs:
        src_path = Path(src_dir)
        if not src_path.exists():
            print(f"Warning: Source directory {src_dir} does not exist")
            continue
        
        # Recursively find all images
        for img_path in src_path.rglob('*'):
            if img_path.suffix.lower() in image_extensions:
                all_images.append(img_path)
    
    print(f"Found {len(all_images)} images in total")
    return all_images


def generate_random_mask(img_size, num_rects=None, seed=None):
    """Generate a random binary mask with rectangular regions."""
    if seed is not None:
        random.seed(seed)
    
    if num_rects is None:
        num_rects = random.randint(3, 8)
    
    mask = Image.new('L', img_size, 0)
    draw = ImageDraw.Draw(mask)
    
    for _ in range(num_rects):
        x1 = random.randint(0, img_size[0] - 1)
        y1 = random.randint(0, img_size[1] - 1)
        x2 = random.randint(x1 + 10, min(x1 + 60, img_size[0]))
        y2 = random.randint(y1 + 10, min(y1 + 60, img_size[1]))
        
        # Randomly decide to fill or outline
        if random.random() > 0.3:
            draw.rectangle([x1, y1, x2, y2], fill=255)
        else:
            # Draw outlined rectangle
            draw.rectangle([x1, y1, x2, y2], outline=255, width=random.randint(2, 5))
    
    return mask


def generate_checkerboard_mask(img_size, grid_size=8):
    """Generate a checkerboard pattern mask."""
    mask = Image.new('L', img_size, 0)
    draw = ImageDraw.Draw(mask)
    
    w, h = img_size
    cell_w = w // grid_size
    cell_h = h // grid_size
    
    for i in range(grid_size):
        for j in range(grid_size):
            if (i + j) % 2 == 0:
                x1 = i * cell_w
                y1 = j * cell_h
                x2 = (i + 1) * cell_w
                y2 = (j + 1) * cell_h
                draw.rectangle([x1, y1, x2, y2], fill=255)
    
    return mask


def process_image(img_path, output_size=(128, 128), mask_type='random', seed=None):
    """Process a single image: resize and generate mask."""
    try:
        # Load and resize image
        img = Image.open(img_path).convert('RGB')
        img_resized = img.resize(output_size, Image.Resampling.LANCZOS)
        
        # Generate mask based on type
        if mask_type == 'random':
            mask = generate_random_mask(output_size, seed=seed)
        elif mask_type == 'checkerboard':
            mask = generate_checkerboard_mask(output_size)
        elif mask_type == 'mixed':
            # Randomly choose between random and checkerboard
            if random.random() > 0.5:
                mask = generate_random_mask(output_size, seed=seed)
            else:
                mask = generate_checkerboard_mask(output_size)
        else:
            raise ValueError(f"Unknown mask type: {mask_type}")
        
        return img_resized, mask
    
    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        return None, None


def create_dataset(source_dirs, output_dir, image_size=128, 
                   mask_type='mixed', val_split=0.2, seed=42):
    """Create a complete dataset with train/val splits."""
    
    # Set global seed for reproducibility
    random.seed(seed)
    np.random.seed(seed)
    
    # Collect all images
    all_images = collect_images(source_dirs)
    
    if len(all_images) == 0:
        print("No images found! Exiting.")
        return
    
    # Shuffle and split
    random.shuffle(all_images)
    val_count = max(1, int(len(all_images) * val_split))
    train_images = all_images[val_count:]
    val_images = all_images[:val_count]
    
    print(f"\nDataset split:")
    print(f"  Training images: {len(train_images)}")
    print(f"  Validation images: {len(val_images)}")
    
    # Create output directories
    train_dir = Path(output_dir) / 'train' / 'train_class'
    val_dir = Path(output_dir) / 'val' / 'val_class'
    
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    
    # Process training images
    print(f"\nProcessing training images...")
    for idx, img_path in enumerate(train_images):
        img, mask = process_image(
            img_path, 
            output_size=(image_size, image_size),
            mask_type=mask_type,
            seed=seed + idx if seed is not None else None
        )
        
        if img is None:
            continue
        
        # Create concatenated image [original | mask]
        combined = Image.new('RGB', (image_size * 2, image_size))
        combined.paste(img, (0, 0))
        combined.paste(mask, (image_size, 0), mask=mask)
        
        # Save
        output_name = f"COCO_train_{idx:06d}.png"
        output_path = train_dir / output_name
        combined.save(output_path)
        
        if (idx + 1) % 5 == 0 or idx == len(train_images) - 1:
            print(f"  Processed {idx + 1}/{len(train_images)} images")
    
    # Process validation images
    print(f"\nProcessing validation images...")
    for idx, img_path in enumerate(val_images):
        img, mask = process_image(
            img_path,
            output_size=(image_size, image_size),
            mask_type=mask_type,
            seed=seed + len(train_images) + idx if seed is not None else None
        )
        
        if img is None:
            continue
        
        # Create concatenated image [original | mask]
        combined = Image.new('RGB', (image_size * 2, image_size))
        combined.paste(img, (0, 0))
        combined.paste(mask, (image_size, 0), mask=mask)
        
        # Save
        output_name = f"COCO_val_{idx:06d}.png"
        output_path = val_dir / output_name
        combined.save(output_path)
        
        if (idx + 1) % 5 == 0 or idx == len(val_images) - 1:
            print(f"  Processed {idx + 1}/{len(val_images)} images")
    
    print(f"\n✓ Dataset created successfully!")
    print(f"  Train directory: {train_dir}")
    print(f"  Val directory: {val_dir}")
    print(f"  Total samples: {len(train_images) + len(val_images)}")


def main():
    parser = argparse.ArgumentParser(description='Generate training dataset from existing images')
    parser.add_argument('--source_dirs', nargs='+', 
                        default=['Datasets/images', 'Datasets/Recover'],
                        help='Source directories containing images')
    parser.add_argument('--output_dir', type=str, default='Datasets/COCOMask',
                        help='Output directory for the dataset')
    parser.add_argument('--image_size', type=int, default=128,
                        help='Size of output images (default: 128)')
    parser.add_argument('--mask_type', type=str, default='mixed',
                        choices=['random', 'checkerboard', 'mixed'],
                        help='Type of mask to generate')
    parser.add_argument('--val_split', type=float, default=0.2,
                        help='Validation split ratio (default: 0.2)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Dataset Generation Tool")
    print("=" * 60)
    print(f"Source directories: {args.source_dirs}")
    print(f"Output directory: {args.output_dir}")
    print(f"Image size: {args.image_size}x{args.image_size}")
    print(f"Mask type: {args.mask_type}")
    print(f"Validation split: {args.val_split*100:.0f}%")
    print(f"Random seed: {args.seed}")
    print("=" * 60)
    
    create_dataset(
        source_dirs=args.source_dirs,
        output_dir=args.output_dir,
        image_size=args.image_size,
        mask_type=args.mask_type,
        val_split=args.val_split,
        seed=args.seed
    )


if __name__ == '__main__':
    main()
