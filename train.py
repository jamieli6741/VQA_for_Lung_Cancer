# train_lidc_model.py
"""
LIDC-IDRI数据集BLIP模型训练脚本
使用方法: python train_lidc_model.py --lidc_path /path/to/LIDC-IDRI --output_dir ./trained_model
"""

import argparse
import os
import json
import torch
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# 导入之前定义的类
from lidc_training_pipeline import LIDCDatasetPreprocessor, LIDCTrainer

def main():
    parser = argparse.ArgumentParser(description='训练LIDC-IDRI BLIP模型')
    parser.add_argument('--lidc_path', type=str, required=True, help='LIDC-IDRI数据集路径')
    parser.add_argument('--output_dir', type=str, default='./trained_lidc_model', help='模型输出目录')
    parser.add_argument('--epochs', type=int, default=10, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=4, help='批量大小')
    parser.add_argument('--learning_rate', type=float, default=1e-5, help='学习率')
    parser.add_argument('--max_samples', type=int, default=None, help='最大样本数（用于快速测试）')
    
    args = parser.parse_args()
    
    print("🚀 开始LIDC-IDRI模型训练...")
    print(f"数据集路径: {args.lidc_path}")
    print(f"输出目录: {args.output_dir}")
    
    # 检查LIDC数据集
    if not os.path.exists(args.lidc_path):
        raise ValueError(f"LIDC数据集路径不存在: {args.lidc_path}")
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        # 1. 数据预处理
        print("\n📊 步骤1: 数据预处理...")
        temp_output = os.path.join(args.output_dir, "temp_processed")
        preprocessor = LIDCDatasetPreprocessor(args.lidc_path, temp_output)
        
        # 解析标注
        print("解析LIDC标注文件...")
        annotations = preprocessor.parse_lidc_annotations()
        print(f"找到 {len(annotations)} 个结节标注")
        
        if len(annotations) == 0:
            raise ValueError("未找到有效的LIDC标注数据，请检查数据集格式")
        
        # 转换为训练数据
        print("转换DICOM文件为训练数据...")
        training_data = preprocessor.convert_dicom_to_images(annotations)
        print(f"生成 {len(training_data)} 个训练样本")
        
        # 限制样本数量（用于快速测试）
        if args.max_samples and len(training_data) > args.max_samples:
            training_data = training_data[:args.max_samples]
            print(f"限制样本数量为: {len(training_data)}")
        
        # 保存预处理数据
        data_file = os.path.join(args.output_dir, "training_data.json")
        with open(data_file, 'w') as f:
            json.dump(training_data, f, indent=2)
        print(f"训练数据已保存: {data_file}")
        
        # 2. 模型训练
        print(f"\n🤖 步骤2: 开始模型训练...")
        trainer = LIDCTrainer(output_dir=args.output_dir)
        
        print(f"训练参数:")
        print(f"  - 训练轮数: {args.epochs}")
        print(f"  - 批量大小: {args.batch_size}")
        print(f"  - 学习率: {args.learning_rate}")
        print(f"  - 训练样本: {len(training_data)}")
        
        # 开始训练
        trained_model = trainer.train(
            training_data=training_data,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate
        )
        
        # 3. 保存训练总结
        print(f"\n📝 步骤3: 保存训练总结...")
        summary = {
            "model_type": "BLIP-VQA-LIDC",
            "base_model": "Salesforce/blip-vqa-base",
            "dataset": "LIDC-IDRI",
            "training_samples": len(training_data),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "output_directory": args.output_dir,
            "annotations_found": len(annotations)
        }
        
        summary_file = os.path.join(args.output_dir, "training_summary.json")
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print("✅ 训练完成!")
        print(f"📁 模型已保存到: {args.output_dir}")
        print(f"🔍 训练总结: {summary_file}")
        
        # 4. 快速验证
        print(f"\n🧪 步骤4: 模型验证...")
        validate_trained_model(args.output_dir)
        
    except Exception as e:
        print(f"❌ 训练失败: {e}")
        raise

def validate_trained_model(model_path):
    """验证训练好的模型"""
    try:
        from transformers import BlipProcessor, BlipForQuestionAnswering
        from PIL import Image
        import numpy as np
        
        print("加载训练好的模型...")
        processor = BlipProcessor.from_pretrained(model_path)
        model = BlipForQuestionAnswering.from_pretrained(model_path)
        
        # 创建测试图像
        test_image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        test_question = "Are there any pulmonary nodules visible in this CT scan?"
        
        # 测试推理
        inputs = processor(test_image, test_question, return_tensors="pt")
        with torch.no_grad():
            outputs = model.generate(**inputs, max_length=50)
        
        answer = processor.decode(outputs[0], skip_special_tokens=True)
        
        print("✅ 模型验证成功!")
        print(f"测试问题: {test_question}")
        print(f"模型回答: {answer}")
        
    except Exception as e:
        print(f"⚠️ 模型验证失败: {e}")

if __name__ == "__main__":
    main()
