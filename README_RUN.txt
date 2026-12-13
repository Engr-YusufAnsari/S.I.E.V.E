RUN_EXP4_GPU - how to run (Windows)

BEFORE (one time)
1. Put these files in the same folder as raid_pipeline.py and your other scripts:
      RUN_EXP4_GPU.bat, gpu_setup.py, exp4_gpu_baselines.py, sieve_common.py (new version), exp3_pretrained.py
2. OPTIONAL but recommended, adds real tweets: download TweepFake from Kaggle (free account):
      https://www.kaggle.com/mtesconi/twitter-deep-fake-text   -> Download
   Unzip it. You need train.csv, validation.csv and test.csv. Put the three files in:
      Research Paper\Literature Papers and Datasets\TweepFake\
   (any folder under Research Paper, Downloads, Desktop or Documents also works; the script finds it)
3. Plug in the laptop, turn sleep off, close games and browsers.

RUN
4. Double-click RUN_EXP4_GPU.bat.
5. Step 1 prints your graphics card. If it is NVIDIA, it installs the GPU build of PyTorch
   (2 to 5 GB download, once). If it is AMD or Intel it says so and uses the CPU (slow, small models).
6. Step 2 downloads the Qwen models (about 1 to 12 GB depending on VRAM) and scores the texts.
   Watch the lines: "... left ~Xm". Do not close the window.
7. When it says EXP4 done, the zip is at Research Paper\raid_results\SIEVE_RESULTS_TO_SEND.zip

WHAT TO SEND ME
- SIEVE_RESULTS_TO_SEND.zip (now includes exp4) and the pasted EXP4 SUMMARY block.
- If anything errors: the last 20 lines of the window, copied as text.
