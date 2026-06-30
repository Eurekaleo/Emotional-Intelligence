# HitEmotion

<p align="center">
  <strong><a href="https://arxiv.org/abs/2602.00971">Unveiling the Cognitive Compass: Theory-of-Mind-Guided Multimodal Emotion Reasoning</a></strong>
</p>

<p align="center">
  <strong>ICLR 2026</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/search/cs?searchtype=author&amp;query=Luo%2C+M"><strong>Meng Luo</strong></a><sup>1</sup>,
  <a href="https://arxiv.org/search/cs?searchtype=author&amp;query=Li%2C+B"><strong>Bobo Li</strong></a><sup>1</sup>,
  <a href="https://arxiv.org/search/cs?searchtype=author&amp;query=Xu%2C+S"><strong>Shanqing Xu</strong></a><sup>2</sup>,
  <a href="https://arxiv.org/search/cs?searchtype=author&amp;query=Zhang%2C+S"><strong>Shize Zhang</strong></a><sup>1</sup>,
  <a href="https://arxiv.org/search/cs?searchtype=author&amp;query=Chen%2C+Q"><strong>Qiuchan Chen</strong></a><sup>2</sup>,
  <a href="https://arxiv.org/search/cs?searchtype=author&amp;query=Han%2C+M"><strong>Menglu Han</strong></a><sup>2</sup>,
  <a href="https://arxiv.org/search/cs?searchtype=author&amp;query=Chen%2C+W"><strong>Wenhao Chen</strong></a><sup>1</sup>,
  <a href="https://arxiv.org/search/cs?searchtype=author&amp;query=Huang%2C+Y"><strong>Yanxiang Huang</strong></a><sup>3</sup>,
  <a href="http://haofei.vip/"><strong>Hao Fei</strong></a><sup>1</sup>,
  <a href="https://www.comp.nus.edu.sg/~leeml/"><strong>Mong-Li Lee</strong></a><sup>1</sup>,
  <a href="https://www.comp.nus.edu.sg/~whsu/"><strong>Wynne Hsu</strong></a><sup>1</sup>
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
