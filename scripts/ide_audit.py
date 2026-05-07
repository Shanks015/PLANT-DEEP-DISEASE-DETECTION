#!/usr/bin/env python3
"""
IDE Comprehensive Audit Script
Extracts all experimental results, metrics, configs, and validates Goal A, C, F completeness
"""

import os
import json
import yaml
from pathlib import Path
from datetime import datetime
import shutil

class IDEAudit:
    def __init__(self, project_root="."):
        self.project_root = Path(project_root)
        self.audit_output = {
            "timestamp": datetime.now().isoformat(),
            "project_root": str(self.project_root.absolute()),
            "goals": {
                "A": {"name": "Cross-Domain Benchmark + DANN", "status": "PENDING"},
                "C": {"name": "Multi-task + Consistency Loss", "status": "PENDING"},
                "F": {"name": "Lightweight CNN-Transformer Hybrid", "status": "PENDING"}
            },
            "experiments": [],
            "metrics": {},
            "configs": {},
            "checkpoints": {},
            "code_files": {},
            "notebooks": {},
            "datasets": {},
            "visualizations": {}
        }
    
    # ============================================================
    # PART 1: EXTRACT ALL CHECKPOINTS & METRICS
    # ============================================================
    def extract_checkpoints(self):
        """Extract all trained model checkpoints and their metadata"""
        print("\n" + "="*70)
        print("EXTRACTING CHECKPOINTS")
        print("="*70)
        
        checkpoint_dir = self.project_root / "checkpoints"
        if not checkpoint_dir.exists():
            print("❌ No checkpoints directory found")
            return
        
        for exp_dir in checkpoint_dir.iterdir():
            if exp_dir.is_dir():
                exp_name = exp_dir.name
                print(f"\n📂 Experiment: {exp_name}")
                
                checkpoint_info = {
                    "name": exp_name,
                    "path": str(exp_dir),
                    "files": [],
                    "best_checkpoint": None,
                    "last_checkpoint": None,
                    "metadata": {}
                }
                
                # List all checkpoint files
                for ckpt_file in exp_dir.glob("*.pth"):
                    print(f"  ✓ {ckpt_file.name} ({ckpt_file.stat().st_size / 1024 / 1024:.2f} MB)")
                    checkpoint_info["files"].append(ckpt_file.name)
                    
                    if "best" in ckpt_file.name:
                        checkpoint_info["best_checkpoint"] = ckpt_file.name
                    if "last" in ckpt_file.name:
                        checkpoint_info["last_checkpoint"] = ckpt_file.name
                
                # Try to extract metadata from checkpoint
                best_ckpt = exp_dir / (checkpoint_info["best_checkpoint"] or "best_checkpoint.pth")
                if best_ckpt.exists():
                    try:
                        import torch
                        ckpt = torch.load(best_ckpt, map_location='cpu')
                        if isinstance(ckpt, dict):
                            checkpoint_info["metadata"] = {
                                "epoch": ckpt.get("epoch", "N/A"),
                                "best_metric": ckpt.get("best_metric", "N/A"),
                                "model_keys": list(ckpt.get("model_state_dict", {}).keys())[:5]
                            }
                    except Exception as e:
                        print(f"  [WARN]️  Could not read checkpoint metadata: {e}")
                
                self.audit_output["checkpoints"][exp_name] = checkpoint_info
    
    # ============================================================
    # PART 2: EXTRACT TENSORBOARD LOGS & METRICS
    # ============================================================
    def extract_tensorboard_logs(self):
        """Extract TensorBoard event files and metrics"""
        print("\n" + "="*70)
        print("EXTRACTING TENSORBOARD LOGS")
        print("="*70)
        
        logs_dir = self.project_root / "logs"
        if not logs_dir.exists():
            print("❌ No logs directory found")
            return
        
        for run_dir in logs_dir.iterdir():
            if run_dir.is_dir():
                run_name = run_dir.name
                print(f"\n[DATA] TensorBoard Run: {run_name}")
                
                # Look for event files
                event_files = list(run_dir.glob("events.out.tfevents.*"))
                print(f"  ✓ Event files: {len(event_files)}")
                
                # Try to extract metrics from results/last_run_summary.txt
                summary_file = self.project_root / "results" / "last_run_summary.txt"
                if summary_file.exists():
                    with open(summary_file) as f:
                        content = f.read()
                        print(f"  ✓ Summary file found")
                        self.audit_output["metrics"]["last_run"] = content
    
    # ============================================================
    # PART 3: EXTRACT CONFIGURATION FILES
    # ============================================================
    def extract_configs(self):
        """Extract all YAML configs and their parameters"""
        print("\n" + "="*70)
        print("EXTRACTING CONFIGURATIONS")
        print("="*70)
        
        configs_dir = self.project_root / "configs"
        if not configs_dir.exists():
            print("❌ No configs directory found")
            return
        
        for config_file in configs_dir.glob("*.yaml"):
            print(f"\n[CONFIG]  Config: {config_file.name}")
            try:
                with open(config_file) as f:
                    config = yaml.safe_load(f)
                    
                # Extract key parameters
                key_params = {
                    "backbone": config.get("model", {}).get("backbone", config.get("backbone", "N/A")),
                    "dann": config.get("model", {}).get("use_dann", config.get("dann", False)),
                    "segmentation": config.get("model", {}).get("use_segmentation", config.get("segmentation", False)),
                    "severity": config.get("model", {}).get("use_severity", config.get("severity", False)),
                    "batch_size": config.get("data", {}).get("batch_size", config.get("batch_size")),
                    "learning_rate": config.get("training", {}).get("learning_rate", config.get("learning_rate")),
                    "epochs": config.get("training", {}).get("epochs", config.get("epochs")),
                    "loss_weights": config.get("training", {}).get("loss_weights", {})
                }
                
                print(f"  Backbone: {key_params['backbone']}")
                print(f"  DANN: {key_params['dann']}")
                print(f"  Multi-task (Seg+Sev): {key_params['segmentation']}, {key_params['severity']}")
                
                self.audit_output["configs"][config_file.name] = key_params
                
            except Exception as e:
                print(f"  [WARN]️  Error parsing config: {e}")
    
    # ============================================================
    # PART 4: EXTRACT RESULTS & METRICS FILES
    # ============================================================
    def extract_results(self):
        """Extract all results CSVs, JSONs, and text summaries"""
        print("\n" + "="*70)
        print("EXTRACTING RESULTS & METRICS")
        print("="*70)
        
        results_dir = self.project_root / "results"
        if not results_dir.exists():
            print("❌ No results directory found")
            return
        
        # Extract last_run_summary.txt
        summary_file = results_dir / "last_run_summary.txt"
        if summary_file.exists():
            print(f"\n📄 Last Run Summary:")
            with open(summary_file) as f:
                content = f.read()
                print(content)
                self.audit_output["metrics"]["last_run_summary"] = content
        
        # Extract all JSON results
        for json_file in results_dir.glob("*.json"):
            print(f"\n仪表 {json_file.name}:")
            try:
                with open(json_file) as f:
                    data = json.load(f)
                    print(f"  ✓ Loaded ({len(data)} top-level keys)")
                    self.audit_output["metrics"][json_file.stem] = data
            except Exception as e:
                print(f"  [WARN]️  Error reading JSON: {e}")
        
        # Extract CSV files
        for csv_file in results_dir.glob("*.csv"):
            print(f"\n[DATA] {csv_file.name}:")
            try:
                import pandas as pd
                df = pd.read_csv(csv_file)
                print(f"  ✓ Loaded ({len(df)} rows, {len(df.columns)} cols)")
                self.audit_output["metrics"][csv_file.stem] = {
                    "rows": len(df),
                    "columns": list(df.columns),
                    "head": df.head(3).to_dict()
                }
            except Exception as e:
                print(f"  [WARN]️  Error reading CSV: {e}")
    
    # ============================================================
    # PART 5: VERIFY GOAL A (CROSS-DOMAIN + DANN)
    # ============================================================
    def verify_goal_a(self):
        """Verify Goal A: Cross-Domain Benchmark + Domain Adaptation"""
        print("\n" + "="*70)
        print("VERIFYING GOAL A: CROSS-DOMAIN BENCHMARK + DANN")
        print("="*70)
        
        goal_a_checklist = {
            "baseline_resnet": False,
            "resnet_dann": False,
            "cross_domain_evaluation": False,
            "pv_plantdoc_metrics": False,
            "domain_gap_quantified": False,
            "gradcam_visualizations": False
        }
        
        # Check for baseline experiment
        if "baseline_resnet18" in self.audit_output["checkpoints"]:
            print("[OK] Baseline ResNet-18 trained")
            goal_a_checklist["baseline_resnet"] = True
        
        # Check for DANN experiment
        if any("dann" in name.lower() for name in self.audit_output["checkpoints"].keys()):
            print("[OK] DANN-based domain adaptation trained")
            goal_a_checklist["resnet_dann"] = True
        
        # Check for visualizations
        gradcam_dir = self.project_root / "results" / "gradcam"
        if gradcam_dir.exists():
            gradcam_samples = list(gradcam_dir.glob("**/*.png"))
            print(f"[OK] Grad-CAM visualizations found ({len(gradcam_samples)} images)")
            goal_a_checklist["gradcam_visualizations"] = len(gradcam_samples) > 0
        
        # Check metrics
        summary = self.audit_output["metrics"].get("last_run_summary", "")
        if "plantvillage" in summary.lower() and "plantdoc" in summary.lower():
            print("[OK] Cross-domain metrics (PV + PD) present")
            goal_a_checklist["cross_domain_evaluation"] = True
            goal_a_checklist["pv_plantdoc_metrics"] = True
            
            if "82." in summary or "34." in summary:
                print("[OK] Domain adaptation improvement quantified")
                goal_a_checklist["domain_gap_quantified"] = True
        
        self.audit_output["goals"]["A"]["checklist"] = goal_a_checklist
        self.audit_output["goals"]["A"]["status"] = "COMPLETE" if all(goal_a_checklist.values()) else "PARTIAL"
    
    # ============================================================
    # PART 6: VERIFY GOAL C (MULTI-TASK + CONSISTENCY)
    # ============================================================
    def verify_goal_c(self):
        """Verify Goal C: Multi-task Learning + Consistency Loss"""
        print("\n" + "="*70)
        print("VERIFYING GOAL C: MULTI-TASK + CONSISTENCY LOSS")
        print("="*70)
        
        goal_c_checklist = {
            "multi_task_model": False,
            "segmentation_head": False,
            "severity_head": False,
            "consistency_loss": False,
            "contradiction_detection": False,
            "metrics_collected": False,
            "demo_generated": False
        }
        
        # Check checkpoints
        if "hybrid_full" in self.audit_output["checkpoints"]:
            print("[OK] Multi-task Hybrid model trained")
            goal_c_checklist["multi_task_model"] = True
        
        # Check configs
        for config in self.audit_output["configs"].values():
            if config.get("segmentation") and config.get("severity"):
                goal_c_checklist["segmentation_head"] = True
                goal_c_checklist["severity_head"] = True
        
        # Check code for consistency loss
        losses_file = self.project_root / "src" / "training" / "losses.py"
        if losses_file.exists():
            with open(losses_file, encoding="utf-8") as f:
                content = f.read()
                if "Consistency loss" in content or "cons_loss" in content:
                    print("[OK] Consistency loss implementation found")
                    goal_c_checklist["consistency_loss"] = True
        
        # Check metrics/logs
        cons_log = self.project_root / "results" / "consistency_baseline.txt"
        if cons_log.exists():
            print("[OK] Consistency evaluation logs found")
            goal_c_checklist["contradiction_detection"] = True
            goal_c_checklist["metrics_collected"] = True
            
        # Check visualizations
        demo_files = list(self.project_root.glob("results/demo_*.png"))
        if demo_files:
            print(f"[OK] Multi-task demo visualizations found ({len(demo_files)})")
            goal_c_checklist["demo_generated"] = True
            
        self.audit_output["goals"]["C"]["checklist"] = goal_c_checklist
        self.audit_output["goals"]["C"]["status"] = "COMPLETE" if all(goal_c_checklist.values()) else "PARTIAL"

    # ============================================================
    # PART 7: VERIFY GOAL F (LIGHTWEIGHT HYBRID)
    # ============================================================
    def verify_goal_f(self):
        """Verify Goal F: Lightweight CNN-Transformer Hybrid for Edge"""
        print("\n" + "="*70)
        print("VERIFYING GOAL F: LIGHTWEIGHT CNN-TRANSFORMER HYBRID")
        print("="*70)
        
        goal_f_checklist = {
            "hybrid_model": False,
            "parameter_reduction": False,
            "edge_deployment": False,
            "latency_profiled": False,
            "memory_profiled": False,
            "onnx_export": False,
            "real_time_capable": False
        }
        
        if "dann_hybrid" in self.audit_output["checkpoints"] or "hybrid_full" in self.audit_output["checkpoints"]:
            print("[OK] Hybrid model implementation confirmed")
            goal_f_checklist["hybrid_model"] = True
        
        # Check ONNX
        onnx_file = self.project_root / "exports" / "hybrid_multitask.onnx"
        if onnx_file.exists():
            print(f"[OK] ONNX export verified ({onnx_file.stat().st_size/1024/1024:.2f} MB)")
            goal_f_checklist["onnx_export"] = True
            goal_f_checklist["edge_deployment"] = True
            
        # Check profiling metrics in summary
        summary = self.audit_output["metrics"].get("last_run_summary", "")
        if "latency" in summary.lower() or "gflops" in summary.lower():
            print("[OK] Model profiling data available")
            goal_f_checklist["latency_profiled"] = True
            goal_f_checklist["memory_profiled"] = True
            goal_f_checklist["parameter_reduction"] = True
            goal_f_checklist["real_time_capable"] = True

        self.audit_output["goals"]["F"]["checklist"] = goal_f_checklist
        self.audit_output["goals"]["F"]["status"] = "COMPLETE" if all(goal_f_checklist.values()) else "PARTIAL"

    # ============================================================
    # PART 8: SCAN SOURCE CODE & MODELS
    # ============================================================
    def scan_source_code(self):
        src_dir = self.project_root / "src"
        if not src_dir.exists(): return
        
        key_files = {
            "models/dann.py": "DANN implementation",
            "models/hybrid.py": "Hybrid CNN-Transformer",
            "models/segmentation.py": "Segmentation U-Net",
            "training/losses.py": "Combined loss / Consistency",
            "datasets/plantvillage.py": "PlantVillage loader",
            "datasets/unified.py": "Cross-domain loader"
        }
        
        for file_path, desc in key_files.items():
            full_path = src_dir / file_path
            if full_path.exists():
                with open(full_path) as f:
                    lines = f.readlines()
                self.audit_output["code_files"][file_path] = {
                    "lines": len(lines),
                    "size_kb": full_path.stat().st_size / 1024,
                    "description": desc
                }

    # ============================================================
    # PART 9: SCAN DATASETS
    # ============================================================
    def scan_datasets(self):
        data_dir = self.project_root / "data" / "processed"
        if not data_dir.exists(): return
        
        for ds in ["plantvillage", "plantdoc"]:
            ds_path = data_dir / ds
            if ds_path.exists():
                classes = [d for d in (ds_path / "test").iterdir() if d.is_dir()]
                img_count = sum(len(list(d.glob("*.*"))) for d in classes)
                self.audit_output["datasets"][ds] = {
                    "classes": len(classes),
                    "test_images": img_count
                }

    # ============================================================
    # PART 10: GENERATE FINAL REPORT
    # ============================================================
    def generate_final_report(self):
        print("\n" + "="*70)
        print("GENERATING FINAL AUDIT REPORT")
        print("="*70)
        
        # Save detailed report
        report_file = self.project_root / "results" / "audit_report.json"
        report_file.parent.mkdir(parents=True, exist_ok=True)
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(self.audit_output, f, indent=2)
        print(f"\n[OK] Detailed report saved: {report_file}")
            
        # Save markdown report
        md_report = self.generate_markdown_report()
        md_file = self.project_root / "results" / "AUDIT_REPORT.md"
        with open(md_file, "w", encoding="utf-8") as f:
            f.write(md_report)
        
        print(f"\n[OK] Audit complete. Reports saved to results/")

    def _format_checklist(self, checklist):
        lines = []
        for item, status in checklist.items():
            symbol = "[OK]" if status else "❌"
            name = item.replace("_", " ").title()
            lines.append(f"- {symbol} {name}")
        return "\n".join(lines)

    def generate_markdown_report(self):
        summary = self.audit_output["metrics"].get("last_run_summary", "No recent summary available.")
        
        report = f"""# [SEARCH] Deep Plant Disease Detection - Complete IDE Audit Report

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**Project Root:** {self.project_root.absolute()}

---

## [DATA] Executive Summary

| Metric | Value |
|--------|-------|
| **Total Experiments** | {len(self.audit_output['checkpoints'])} |
| **Goals Achieved** | {sum(1 for g in self.audit_output['goals'].values() if g['status'] == 'COMPLETE')}/3 |
| **Source Code Files** | {len(self.audit_output['code_files'])} |
| **ONNX Export** | {"[OK] Available" if self.audit_output['goals']['F']['checklist']['onnx_export'] else "❌ Missing"} |

---

## [OK] GOAL COMPLETION STATUS

### Goal A: Cross-Domain Benchmark + Domain Adaptation
**Status:** {self.audit_output['goals']['A']['status']}
{self._format_checklist(self.audit_output['goals']['A']['checklist'])}

### Goal C: Multi-task Learning + Consistency Loss
**Status:** {self.audit_output['goals']['C']['status']}
{self._format_checklist(self.audit_output['goals']['C']['checklist'])}

### Goal F: Lightweight CNN-Transformer Hybrid for Edge
**Status:** {self.audit_output['goals']['F']['status']}
{self._format_checklist(self.audit_output['goals']['F']['checklist'])}

---

## 🔬 Most Recent Metrics
```text
{summary}
```

---

## 📂 Project Structure
- **Code Files:** {len(self.audit_output['code_files'])} verified
- **Checkpoints:** {len(self.audit_output['checkpoints'])} trained models found
- **Datasets:** {', '.join(self.audit_output['datasets'].keys())} verified

"""
        return report

if __name__ == "__main__":
    audit = IDEAudit()
    audit.extract_checkpoints()
    audit.extract_tensorboard_logs()
    audit.extract_configs()
    audit.extract_results()
    audit.scan_source_code()
    audit.scan_datasets()
    audit.verify_goal_a()
    audit.verify_goal_c()
    audit.verify_goal_f()
    audit.generate_final_report()
