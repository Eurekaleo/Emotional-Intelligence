# HitEmotion

<p align="center">
  <strong><a href="https://arxiv.org/abs/2602.00971">Unveiling the Cognitive Compass: Theory-of-Mind-Guided Multimodal Emotion Reasoning</a></strong>
</p>

<p align="center">
  <strong>ICLR 2026</strong>
</p>

<p align="center">
  <a href="https://eurekaleo.github.io/"><strong>Meng Luo</strong></a><sup>1</sup>,
  <a href="https://www.libobo.site/"><strong>Bobo Li</strong></a><sup>1</sup>,
  <strong>Shanqing Xu</strong><sup>2</sup>,
  <strong>Shize Zhang</strong><sup>1</sup>,
  <strong>Qiuchan Chen</strong><sup>2</sup>,
  <strong>Menglu Han</strong><sup>2</sup>,
  <strong>Wenhao Chen</strong><sup>1</sup>,
  <strong>Yanxiang Huang</strong><sup>3</sup>,
  <a href="https://haofei.vip/"><strong>Hao Fei</strong></a><sup>1</sup>,
  <a href="https://www.comp.nus.edu.sg/cs/people/leeml/"><strong>Mong-Li Lee</strong></a><sup>1</sup>,
  <a href="https://www.comp.nus.edu.sg/cs/people/whsu/"><strong>Wynne Hsu</strong></a><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup>National University of Singapore &nbsp;
  <sup>2</sup>Huazhong University of Science and Technology &nbsp;
  <sup>3</sup>The Hong Kong Polytechnic University
</p>

<p align="center">
  <a href="https://HitEmotion.github.io/"><img src="https://img.shields.io/badge/Project-Page-green" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2602.00971"><img src="https://img.shields.io/badge/Paper-arXiv-orange" alt="Paper"></a>
  <a href="https://arxiv.org/pdf/2602.00971"><img src="https://img.shields.io/badge/PDF-arXiv-red" alt="PDF"></a>
  <a href="https://huggingface.co/datasets/Eureka-Leo/Emotion.Intelligence"><img src="https://img.shields.io/badge/Dataset-Hugging%20Face-yellow" alt="Dataset"></a>
</p>

A holistic benchmark and toolkit for evaluating and enhancing the cognition-based emotional understanding capabilities of Multimodal Large Language Models (MLLMs) grounded by Theory-of-Mind (ToM).

https://huggingface.co/datasets/Eureka-Leo/Emotion.Intelligence

## Repository Structure

### `/data`
-   **/without_prompt**: Contains the raw dataset samples for all tasks in JSON format.
-   **/with_prompt**: Contains dataset samples enhanced with ToM-driven prompts for all tasks, also in JSON format.

### `/code`
-   **/test_code**: Contains execution scripts for all models.
-   **/evaluation_code**: Contains evaluation scripts for all tasks.
-   **/train_code**: Contains scripts for generating our Chain-of-Thought (CoT) training data.
