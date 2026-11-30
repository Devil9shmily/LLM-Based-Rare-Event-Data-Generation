# LLM-Based Rare-Event Data Generation with Real-Data Guidance and Quality Feedback

Anonymous supplementary research materials. This repository includes the generated event data, historical prompt notes and audit scripts, distribution comparisons, and the downstream detector implementation. No API key is needed to inspect or convert the released data.

## Contents
- `data/generated/`: six original multi-vehicle JSON files, 500 sequences per MNS/SDC/CC (1,500 total).
- `data/sdc_comparison/`: three 500-sequence SDC comparison inputs. Gao-style and PI-TSTR-style are method-inspired reconstructions, **not** official datasets, exact reproductions or raw external LLM API outputs. See the preserved provenance note in `results/baseline_construction/`.
- `analysis/`: historical real-data prior statistics script, with configurable paths and train-only default for this release.
- `prompts/`: original bilingual video-oriented notes and clearly labelled reconstructed trajectory/feedback templates.
- `quality/`: historical core-pair validator and translated Gemini checklist.
- `preprocessing/`, `evaluation/`: original conversion and comparison algorithms with portable defaults.
- `downstream/`: supplied DynamicSTGCN model and training script, with CLI paths; a newly written test entry point.
- `results/`: recovered historical summaries and reported downstream numbers. The latter are transcribed results, not independently rerun training logs.

## Installation
```bash
pip install -r requirements.txt
```
Install a CUDA-compatible PyTorch build appropriate to your machine for GPU training.

## 1. Real-data statistics
Prepare authorized SO-TAD_UAV and VisDrone graph tensors with keys `x` and `y`. The input shape is `[B,20,40,11]`, with feature order `[cx,cy,w,h,area,aspect,vx,vy,speed,ax,ay]`. Real datasets and first-stage checkpoint are not redistributed. The original prior script traversed train/val/test; the released entry point defaults to train only. The exact historical split used for prompt construction cannot be established from the supplied records.
```bash
python analysis/extract_real_statistics.py --data-dir /path/to/real_graph --output outputs/prior.json
```

## 2. Prompts and quality audit
See `prompts/README.md`. Generation and feedback use web interfaces. The checklist and original validator have distinct scopes. The validator tests core A/B tracks, not every background track or every collection-level requirement.
```bash
python quality/validate_trajectories.py --input_dir data/generated --output_dir outputs/quality_audit
```
This command is a fresh audit under the historical rules, not a reconstruction of the historical candidate acceptance rates. The archived 300-sample summary has 100% retention; its failed-sample CSV contains only a header.

## 3. Convert all 1,500 sequences
```bash
python preprocessing/build_multivehicle_pt.py
```
The converter retains background vehicles and produces `outputs/generated_1500_train.pt` and metadata. For the SDC comparison, use the separate core-pair converter on a directory containing only the chosen method JSON; it retains A/B and zero-pads other nodes. The old converter name/count warning does not restrict it to 300 samples.
```bash
mkdir -p outputs/sdc/gao outputs/sdc/pitstr outputs/sdc/ours
cp data/sdc_comparison/Gao_style_SDC_500.json outputs/sdc/gao/
cp data/sdc_comparison/PI_TSTR_style_SDC_500.json outputs/sdc/pitstr/
cp data/sdc_comparison/Ours_SDC_500_reference.json outputs/sdc/ours/
for method in gao pitstr ours; do
  python preprocessing/build_core_pair_pt.py --input_dir outputs/sdc/$method --output_pt outputs/$method.pt --metadata_json outputs/${method}_metadata.json
done
```

## 4. Compare with real distributions
```bash
python evaluation/compare_multivehicle.py --sotad_pt /path/to/sotad/train.pt --visdrone_pt /path/to/visdrone/train.pt
python evaluation/compare_core_pairs.py --gpt_pt outputs/gao.pt --sotad_pt /path/to/sotad/train.pt --visdrone_pt /path/to/visdrone/train.pt --output_dir outputs/gao_comparison
```
Repeat the second command for each SDC method. Real SO-TAD pair identities are proxies, not ground-truth collision-pair annotations or verified SDC-only samples. Full-set vehicle statistics include background tracks; SDC comparisons use only A/B. Wasserstein distances measure feature-distribution differences, not physical realism by themselves.

## 5. Downstream training and testing
```bash
python downstream/train_stage2.py --real-dir /path/to/sotad --stage1 /path/to/stage1.pth --generated-pt outputs/ours.pt --gen-num 500 --save-path outputs/ours.pth
python downstream/test.py --test-pt /path/to/sotad/test.pt --checkpoint outputs/ours.pth
```
Use the same settings for all three SDC inputs. For scale experiments, use `outputs/generated_1500_train.pt` with `--gen-num 0,100,300,500,1000,1500` as separate runs (one integer per command). For zero augmentation, no generated PT is required. The supplied training script uses AdamW, learning rate and weight decay 1e-5, 100 epochs, seed 42, batch size **64**, unresampled real validation, repeated real positives and 1:2 training negative sampling. It freezes Block 1 parameters, selects by validation F1, and uses binary argmax (0.5 apart from ties). The supplied model uses alpha=beta=0.5 and sigma_d=sigma_v=1.0. Confirm these against the exact historical run configuration: the manuscript previously listed batch size 32. CLI refactoring does not establish which configuration produced every historical result.

## Reproducibility and release scope
The original Stage-1 checkpoint, full real datasets, exact final prompts, Gemini transcripts and full raw training logs were not supplied. Full downstream reproduction requires these external inputs; no claim of exact reproduction is made. No real data or manuscript source is included. Review third-party data redistribution rights before making the repository public. The archive does not grant a license on behalf of the authors.

## Release verification
All nine JSON files were parsed; the six primary files contain 1,500 unique sequences (500 per category). The multi-vehicle conversion completed with shape `(1500,20,40,11)`, and all three SDC core-pair conversions completed with shape `(500,20,40,11)`. The model passed a CPU forward smoke test with output shape `(2,2)`. A new audit of the released 1,500 sequences under the historical A/B validator passed all four implemented checks; its summaries are in `results/release_core_pair_audit/`. This is a post-release audit of retained data, not the historical final candidate batch or proof of full physical validity. Full real-data comparison and downstream training were not rerun.

**Reported-metric verification:** The three reported downstream comparison rows imply positive prevalences of approximately 4.046%, 4.026%, and 4.039% from accuracy, precision and recall, close to the documented validation prevalence (554/13,720), not the test prevalence (1,021/19,812). The values have been preserved as supplied; the split and aggregation must be confirmed from original prediction logs or confusion matrices before labeling them as test results in a publication. No metrics were silently changed.
