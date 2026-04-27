#!/usr/bin/env python3
"""
Dataset Downloader Script
支持下载多个常用数据集用于图像修复/分割任务
"""

import os
import sys
import argparse
import zipfile
import tarfile
from pathlib import Path

def download_coco_subset(output_dir, num_images=100):
    """
    下载 COCO 数据集的子集（验证集的一部分）
    由于 COCO 数据集较大，这里只下载少量示例图片
    """
    print(f"📥 准备下载 COCO 子集 ({num_images} 张图片)...")
    
    # 创建输出目录
    train_dir = Path(output_dir) / "COCO" / "train"
    val_dir = Path(output_dir) / "COCO" / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    
    # 使用公开的示例图片链接（来自 COCO 验证集）
    # 这些是稳定的公开链接
    coco_sample_urls = [
        "http://images.cocodataset.org/val2017/000000000009.jpg",
        "http://images.cocodataset.org/val2017/000000000025.jpg",
        "http://images.cocodataset.org/val2017/000000000034.jpg",
        "http://images.cocodataset.org/val2017/000000000046.jpg",
        "http://images.cocodataset.org/val2017/000000000058.jpg",
        "http://images.cocodataset.org/val2017/000000000074.jpg",
        "http://images.cocodataset.org/val2017/000000000080.jpg",
        "http://images.cocodataset.org/val2017/000000000087.jpg",
        "http://images.cocodataset.org/val2017/000000000095.jpg",
        "http://images.cocodataset.org/val2017/000000000100.jpg",
        "http://images.cocodataset.org/val2017/000000000119.jpg",
        "http://images.cocodataset.org/val2017/000000000139.jpg",
        "http://images.cocodataset.org/val2017/000000000155.jpg",
        "http://images.cocodataset.org/val2017/000000000179.jpg",
        "http://images.cocodataset.org/val2017/000000000192.jpg",
        "http://images.cocodataset.org/val2017/000000000210.jpg",
        "http://images.cocodataset.org/val2017/000000000224.jpg",
        "http://images.cocodataset.org/val2017/000000000241.jpg",
        "http://images.cocodataset.org/val2017/000000000257.jpg",
        "http://images.cocodataset.org/val2017/000000000271.jpg",
    ]
    
    import requests
    from tqdm import tqdm
    
    downloaded = 0
    for i, url in enumerate(tqdm(coco_sample_urls[:num_images], desc="Downloading COCO")):
        try:
            response = requests.get(url, stream=True, timeout=30)
            if response.status_code == 200:
                filename = url.split("/")[-1]
                save_path = train_dir / filename if i < len(coco_sample_urls) * 0.8 else val_dir / filename
                
                with open(save_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                downloaded += 1
        except Exception as e:
            print(f"⚠️  下载失败 {url}: {e}")
    
    print(f"✅ COCO 子集下载完成：{downloaded} 张图片")
    print(f"   - 训练集：{train_dir}")
    print(f"   - 验证集：{val_dir}")
    return downloaded


def download_lvis_subset(output_dir, num_images=50):
    """
    下载 LVIS 数据集的示例图片
    """
    print(f"📥 准备下载 LVIS 子集 ({num_images} 张图片)...")
    
    output_dir = Path(output_dir) / "LVIS"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # LVIS 基于 COCO，使用类似的图片
    lvis_sample_urls = [
        "http://images.cocodataset.org/val2017/000000000285.jpg",
        "http://images.cocodataset.org/val2017/000000000297.jpg",
        "http://images.cocodataset.org/val2017/000000000312.jpg",
        "http://images.cocodataset.org/val2017/000000000328.jpg",
        "http://images.cocodataset.org/val2017/000000000345.jpg",
        "http://images.cocodataset.org/val2017/000000000362.jpg",
        "http://images.cocodataset.org/val2017/000000000378.jpg",
        "http://images.cocodataset.org/val2017/000000000395.jpg",
        "http://images.cocodataset.org/val2017/000000000412.jpg",
        "http://images.cocodataset.org/val2017/000000000429.jpg",
    ]
    
    import requests
    from tqdm import tqdm
    
    downloaded = 0
    for url in tqdm(lvis_sample_urls[:num_images], desc="Downloading LVIS"):
        try:
            response = requests.get(url, stream=True, timeout=30)
            if response.status_code == 200:
                filename = url.split("/")[-1]
                save_path = output_dir / filename
                
                with open(save_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                downloaded += 1
        except Exception as e:
            print(f"⚠️  下载失败 {url}: {e}")
    
    print(f"✅ LVIS 子集下载完成：{downloaded} 张图片")
    return downloaded


def download_custom_url(url, output_dir):
    """
    下载自定义 URL 的数据集
    """
    print(f"📥 从 {url} 下载...")
    
    output_dir = Path(output_dir) / "custom"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    import requests
    filename = url.split("/")[-1].split("?")[0]
    save_path = output_dir / filename
    
    try:
        response = requests.get(url, stream=True, timeout=60)
        if response.status_code == 200:
            total_size = int(response.headers.get('content-length', 0))
            
            from tqdm import tqdm
            with open(save_path, 'wb') as f, tqdm(
                desc=filename,
                total=total_size,
                unit='B',
                unit_scale=True,
                unit_divisor=1024,
            ) as bar:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    bar.update(len(chunk))
            
            # 如果是压缩包，自动解压
            if save_path.suffix in ['.zip', '.tar', '.gz', '.tgz']:
                print(f"📦 解压 {save_path}...")
                if save_path.suffix == '.zip':
                    with zipfile.ZipFile(save_path, 'r') as zip_ref:
                        zip_ref.extractall(output_dir)
                elif save_path.suffix in ['.tar', '.gz', '.tgz']:
                    with tarfile.open(save_path, 'r:*') as tar_ref:
                        tar_ref.extractall(output_dir)
                print(f"✅ 解压完成到 {output_dir}")
            else:
                print(f"✅ 下载完成：{save_path}")
            
            return True
        else:
            print(f"❌ 下载失败：HTTP {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ 下载错误：{e}")
        return False


def generate_synthetic_dataset(output_dir, num_images=50):
    """
    如果没有网络，生成合成数据集
    """
    print(f"🎨 生成合成数据集 ({num_images} 张图片)...")
    
    import numpy as np
    from PIL import Image, ImageDraw
    
    output_dir = Path(output_dir) / "synthetic"
    train_dir = output_dir / "train"
    val_dir = output_dir / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    
    np.random.seed(42)
    
    for i in range(num_images):
        # 创建随机彩色图像
        img = Image.new('RGB', (256, 256))
        draw = ImageDraw.Draw(img)
        
        # 随机背景
        bg_color = tuple(np.random.randint(50, 200, 3).tolist())
        draw.rectangle([0, 0, 256, 256], fill=bg_color)
        
        # 随机形状
        for _ in range(np.random.randint(3, 8)):
            shape_type = np.random.choice(['rectangle', 'ellipse', 'polygon'])
            color = tuple(np.random.randint(0, 255, 3).tolist())
            
            if shape_type == 'rectangle':
                x1, y1 = np.random.randint(0, 200, 2)
                x2, y2 = x1 + np.random.randint(20, 60), y1 + np.random.randint(20, 60)
                draw.rectangle([x1, y1, x2, y2], fill=color)
            elif shape_type == 'ellipse':
                x1, y1 = np.random.randint(0, 200, 2)
                x2, y2 = x1 + np.random.randint(20, 60), y1 + np.random.randint(20, 60)
                draw.ellipse([x1, y1, x2, y2], fill=color)
            else:
                points = [(np.random.randint(0, 256), np.random.randint(0, 256)) for _ in range(4)]
                draw.polygon(points, fill=color)
        
        # 保存到训练集或验证集
        save_dir = train_dir if i < num_images * 0.8 else val_dir
        img.save(save_dir / f"synthetic_{i:04d}.png")
    
    print(f"✅ 合成数据集生成完成：{num_images} 张图片")
    print(f"   - 训练集：{train_dir} ({num_images * 8 // 10} 张)")
    print(f"   - 验证集：{val_dir} ({num_images * 2 // 10} 张)")
    return num_images


def main():
    parser = argparse.ArgumentParser(description="下载数据集用于图像修复/分割任务")
    parser.add_argument("--coco", action="store_true", help="下载 COCO 子集")
    parser.add_argument("--lvis", action="store_true", help="下载 LVIS 子集")
    parser.add_argument("--url", type=str, help="自定义数据集 URL")
    parser.add_argument("--synthetic", action="store_true", help="生成合成数据集（无需网络）")
    parser.add_argument("--output_dir", type=str, default="Datasets", help="输出目录")
    parser.add_argument("--num_images", type=int, default=50, help="下载/生成的图片数量")
    
    args = parser.parse_args()
    
    # 如果没有指定任何选项，显示帮助
    if not any([args.coco, args.lvis, args.url, args.synthetic]):
        print("📊 数据集下载工具")
        print("\n用法示例:")
        print("  python download_dataset.py --coco --num_images 100")
        print("  python download_dataset.py --lvis --num_images 50")
        print("  python download_dataset.py --url 'http://example.com/dataset.zip'")
        print("  python download_dataset.py --synthetic --num_images 100")
        print("\n选项:")
        parser.print_help()
        return
    
    # 创建输出目录
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    if args.coco:
        download_coco_subset(args.output_dir, args.num_images)
    
    if args.lvis:
        download_lvis_subset(args.output_dir, args.num_images)
    
    if args.url:
        download_custom_url(args.url, args.output_dir)
    
    if args.synthetic:
        generate_synthetic_dataset(args.output_dir, args.num_images)
    
    print("\n✅ 所有任务完成！")
    print(f"📁 数据集位置：{args.output_dir}")
    print("\n下一步：运行预处理脚本")
    print("  python generate_dataset.py --source_dirs Datasets/<dataset_name>")


if __name__ == "__main__":
    main()
