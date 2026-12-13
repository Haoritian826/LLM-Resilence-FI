# Evaluating LLM Resilience through HPC-Accelerated Fault Injection

The growing deployment of large language models (LLMs) in critical applications raises concerns about their resilience to hardware faults. However, systematically evaluating LLM resilience through fault injection requires extensive inference workloads, resulting in substantial computational costs.

In this work, we develop a parallel fault injection framework that combines multi-GPU parallelism with intra-GPU concurrency to accelerate resilience evaluation. We conduct over 800,000 single-bit fault injections across six LLMs and three downstream tasks. We first evaluate the impact of random bit flips in model weights on inference accuracy, followed by an investigation of fault sensitivity across different weight locations and numerical representations.

Experimental results reveal substantial variations in fault sensitivity across downstream tasks and model components. The most significant exponent bit dominates BF16 fault sensitivity, while INT8 quantization improves resilience. Furthermore, our parallel framework achieves a 6.42× end-to-end speedup and a 10.51× evaluation-phase speedup on four NVIDIA H200 GPUs for Qwen3-8B on ARC-Challenge.

[Read the full paper](COSC738_Course_Paper.pdf)

## Repository Structure

```text
├── reproduction/                    Experiment implementation
│   ├── matrix/                      Experiment framework
│   │   ├── design.py                Models, datasets and experiment settings
│   │   ├── work.py                  Fault location and bit selection
│   │   ├── runner.py                Multi-GPU execution and task distribution
│   │   ├── tasks.py                 Task-specific inference and scoring
│   │   └── report.py                Statistical analysis and result aggregation
│   ├── hpc/
│   │   └── matrix.slurm             HPC job submission
│   ├── assets/                      ARC-Challenge dataset
│   ├── model.py                     Model loading and numerical formats
│   ├── faults.py                    Bit-flip injection and weight restoration
│   ├── evaluate.py                  ARC answer parsing
│   └── requirements-inference.txt   Inference dependencies
│
├── results/                         Experimental results
│   ├── reliability/
│   │   └── reliability.csv          Accuracy loss and confidence intervals
│   ├── performance/
│   │   └── timings.csv              Runtime and GPU performance measurements
│   ├── traces/                      Execution traces and paired predictions
│   └── metadata/                    Hardware, software and experiment settings
│
├── analysis/                        Paper figure and table generation
│   ├── figures.py                   Generate Figures 1–6
│   ├── tables.py                    Generate Tables I–IV
│   └── requirements.txt             Analysis dependencies
│
├── reproduce.py                     Verify results and rebuild figures and tables
└── COSC738_Course_Paper.pdf         Final course paper
```

## Reproducing Results

Python 3.11 is required.

**Verify archived results**

```bash
python -B reproduce.py --verify-only
```

**Regenerate paper figures and tables**

```bash
python -m pip install -r analysis/requirements.txt
python -B reproduce.py
```

Both operations use the provided experimental results and require no GPU.

**Run fault injection experiments**

The experiment implementation is provided in `reproduction/`. Rerunning experiments requires compatible GPU hardware, model checkpoints, datasets and the dependencies listed in `reproduction/requirements-inference.txt`.
