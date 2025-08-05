# model_config.py
"""
模型配置和管理
"""

import os
import json
from pathlib import Path

class ModelConfig:
    """模型配置管理类"""
    
    def __init__(self, config_file="model_config.json"):
        self.config_file = config_file
        self.config = self.load_config()
    
    def load_config(self):
        """加载配置文件"""
        default_config = {
            "models": {
                "blip_base": {
                    "name": "通用BLIP模型",
                    "path": "Salesforce/blip-vqa-base",
                    "type": "pretrained",
                    "description": "通用图像问答模型",
                    "medical_optimized": False
                },
                "lidc_finetuned": {
                    "name": "LIDC微调模型",
                    "path": "./trained_lidc_model",
                    "type": "finetuned", 
                    "description": "在LIDC-IDRI数据上微调的肺癌专用模型",
                    "medical_optimized": True,
                    "training_data": "LIDC-IDRI",
                    "base_model": "Salesforce/blip-vqa-base"
                }
            },
            "default_model": "lidc_finetuned",
            "generation_params": {
                "max_length": 80,
                "num_beams": 5,
                "temperature": 1.0,
                "do_sample": False
            }
        }
        
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                # 合并默认配置
                for key in default_config:
                    if key not in config:
                        config[key] = default_config[key]
                return config
            except Exception as e:
                print(f"配置文件加载失败，使用默认配置: {e}")
                return default_config
        else:
            # 创建默认配置文件
            self.save_config(default_config)
            return default_config
    
    def save_config(self, config=None):
        """保存配置文件"""
        if config is None:
            config = self.config
        
        try:
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"配置文件保存失败: {e}")
    
    def get_available_models(self):
        """获取可用模型列表"""
        available_models = {}
        
        for model_id, model_info in self.config["models"].items():
            model_info_copy = model_info.copy()
            
            # 检查模型是否存在
            if model_info["type"] == "pretrained":
                model_info_copy["available"] = True
                model_info_copy["status"] = "✅ 在线可用"
            else:
                model_path = model_info["path"]
                if os.path.exists(model_path):
                    # 检查是否包含必要文件
                    required_files = ["config.json", "pytorch_model.bin"]
                    all_exist = all(os.path.exists(os.path.join(model_path, f)) for f in required_files)
                    
                    if all_exist:
                        model_info_copy["available"] = True
                        model_info_copy["status"] = "✅ 本地可用"
                    else:
                        model_info_copy["available"] = False
                        model_info_copy["status"] = "⚠️ 文件不完整"
                else:
                    model_info_copy["available"] = False
                    model_info_copy["status"] = "❌ 未找到"
            
            available_models[model_id] = model_info_copy
        
        return available_models
    
    def add_custom_model(self, model_id, name, path, description="自定义模型"):
        """添加自定义模型"""
        self.config["models"][model_id] = {
            "name": name,
            "path": path,
            "type": "custom",
            "description": description,
            "medical_optimized": False
        }
        self.save_config()
    
    def get_model_info(self, model_id):
        """获取特定模型信息"""
        return self.config["models"].get(model_id)
    
    def update_model_path(self, model_id, new_path):
        """更新模型路径"""
        if model_id in self.config["models"]:
            self.config["models"][model_id]["path"] = new_path
            self.save_config()
    
    def get_generation_params(self):
        """获取生成参数"""
        return self.config["generation_params"]
    
    def update_generation_params(self, **kwargs):
        """更新生成参数"""
        self.config["generation_params"].update(kwargs)
        self.save_config()

# 医学问题模板
MEDICAL_QUESTION_TEMPLATES = {
    "malignancy_assessment": [
        "Is there evidence of malignancy in this CT scan?",
        "What is the likelihood of cancer in the detected nodules?",
        "Are there any suspicious malignant characteristics?"
    ],
    "nodule_detection": [
        "Are there any pulmonary nodules visible in this scan?",
        "How many nodules can you identify?",
        "What is the size and location of detected nodules?"
    ],
    "characteristics": [
        "Describe the characteristics of any nodules present.",
        "Are there any calcifications visible?",
        "Does the nodule show spiculated margins?",
        "What is the texture of the detected abnormalities?"
    ],
    "diagnosis_support": [
        "What diagnostic recommendations would you make?",
        "Is follow-up imaging recommended?",
        "What additional tests might be needed?"
    ]
}

def get_medical_questions(category=None):
    """获取医学问题模板"""
    if category:
        return MEDICAL_QUESTION_TEMPLATES.get(category, [])
    else:
        all_questions = []
        for questions in MEDICAL_QUESTION_TEMPLATES.values():
            all_questions.extend(questions)
        return all_questions

# 模型评估指标
class ModelEvaluator:
    """模型评估类"""
    
    def __init__(self):
        self.metrics = {}
    
    def evaluate_response_quality(self, question, answer, expected_keywords=None):
        """评估回答质量"""
        score = 0
        feedback = []
        
        # 基本长度检查
        if len(answer.split()) > 5:
            score += 20
            feedback.append("✅ 回答长度适中")
        else:
            feedback.append("⚠️ 回答过于简短")
        
        # 医学术语检查
        medical_terms = [
            "nodule", "malignancy", "benign", "calcification", 
            "spiculation", "pleura", "parenchyma", "lesion"
        ]
        
        found_terms = [term for term in medical_terms if term.lower() in answer.lower()]
        if found_terms:
            score += min(len(found_terms) * 10, 40)
            feedback.append(f"✅ 包含医学术语: {', '.join(found_terms)}")
        
        # 关键词匹配（如果提供）
        if expected_keywords:
            matched_keywords = [kw for kw in expected_keywords if kw.lower() in answer.lower()]
            if matched_keywords:
                score += min(len(matched_keywords) * 15, 30)
                feedback.append(f"✅ 匹配关键词: {', '.join(matched_keywords)}")
        
        # 置信度评估
        confidence_indicators = ["likely", "possible", "suggests", "indicates", "appears"]
        if any(indicator in answer.lower() for indicator in confidence_indicators):
            score += 10
            feedback.append("✅ 表达了适当的不确定性")
        
        return min(score, 100), feedback
    
    def benchmark_model(self, model, processor, test_cases):
        """模型基准测试"""
        results = {
            "total_cases": len(test_cases),
            "avg_response_time": 0,
            "avg_quality_score": 0,
            "detailed_results": []
        }
        
        total_time = 0
        total_score = 0
        
        for i, test_case in enumerate(test_cases):
            start_time = time.time()
            
            # 生成回答
            inputs = processor(
                test_case["image"], 
                test_case["question"], 
                return_tensors="pt"
            )
            
            with torch.no_grad():
                outputs = model.generate(**inputs, max_length=80)
            
            answer = processor.decode(outputs[0], skip_special_tokens=True)
            response_time = time.time() - start_time
            
            # 评估质量
            quality_score, feedback = self.evaluate_response_quality(
                test_case["question"], 
                answer, 
                test_case.get("expected_keywords")
            )
            
            total_time += response_time
            total_score += quality_score
            
            results["detailed_results"].append({
                "case_id": i,
                "question": test_case["question"],
                "answer": answer,
                "response_time": response_time,
                "quality_score": quality_score,
                "feedback": feedback
            })
        
        results["avg_response_time"] = total_time / len(test_cases)
        results["avg_quality_score"] = total_score / len(test_cases)
        
        return results

# 使用示例和配置检查
def check_model_setup():
    """检查模型设置"""
    config = ModelConfig()
    available_models = config.get_available_models()
    
    print("📋 模型配置检查:")
    print("=" * 50)
    
    for model_id, model_info in available_models.items():
        print(f"\n🤖 {model_info['name']}")
        print(f"   路径: {model_info['path']}")
        print(f"   状态: {model_info['status']}")
        print(f"   医学优化: {'是' if model_info.get('medical_optimized', False) else '否'}")
        
        if not model_info['available']:
            print(f"   ⚠️ 问题: 模型不可用")
            if model_info['type'] == 'finetuned':
                print(f"   💡 解决方案: 运行训练脚本生成模型")
    
    print("\n" + "=" * 50)
    
    # 检查推荐配置
    has_medical_model = any(
        model['available'] and model.get('medical_optimized', False) 
        for model in available_models.values()
    )
    
    if has_medical_model:
        print("✅ 推荐: 已配置医学专用模型")
    else:
        print("⚠️ 建议: 训练LIDC微调模型以获得更好的医学诊断效果")
    
    return available_models

if __name__ == "__main__":
    # 运行配置检查
    check_model_setup()
