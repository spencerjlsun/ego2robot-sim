# Ego2Robot

**Jianli Sun**  
Institute of Automation, Chinese Academy of Science

[交互项目页](https://spencerjlsun.github.io/ego2robot-sim/) · [技术报告 PDF](report.pdf) · [66 秒演示片](film.mp4) · [开度与排距扫描 CSV](grid.csv) · [旋盖时序 CSV](cap.csv)

[![Ego2Robot · 双臂托盘重放](hero.jpg)](https://spencerjlsun.github.io/ego2robot-sim/)

从演示中的物体变化出发，重新规划适合夹爪的动作。网页可以拖动时间轴查看双臂如何松爪回腕，也能检查 289 次仿真重放中的指背碰撞。每组都到达摆放终态，149 组在过程中碰到邻排。

本仓库用于展示研究方法和汇总证据。机械臂画面均为仿真。物体几何与相机配准包含人工假设，尚未验证实机性能或策略学习收益。网页为静态 HTML、CSS 与 JavaScript，无须 API 凭据。下载仓库后可打开 index.html。

## 来源与修改

托盘、收纳参考 [HoyerChou / EgocentricVideos](https://huggingface.co/datasets/HoyerChou/EgocentricVideos)，[Apache 2.0](Apache-2.0.txt)。旋盖、工厂和插接分别参考 [SmartDeer](https://huggingface.co/datasets/SmartDeer/egocentric-manipulation-sample)、[Galafinger Labs](https://huggingface.co/datasets/galafinger/factory-egocentric-sample) 和 [HumynLabs](https://huggingface.co/datasets/humyn-labs/APAC-Egocentric-Monocular-Labeled)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。片段经选择、静音、裁切、重定时、局部修补、仿真重绘或前景合成。机器人模型来自 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)。

两段第三视角搅拌来源于 [YouCook2](https://youcook2.eecs.umich.edu/) 的 [TornadoLabs 索引](https://huggingface.co/datasets/TornadoLabs/youcook2)，[面糊](https://www.youtube.com/watch?v=DHpQOhQhW3A) 与 [蛋液](https://www.youtube.com/watch?v=xS78EktJZZA) 仅展示纯仿真。详细实验设定及局限见报告。
