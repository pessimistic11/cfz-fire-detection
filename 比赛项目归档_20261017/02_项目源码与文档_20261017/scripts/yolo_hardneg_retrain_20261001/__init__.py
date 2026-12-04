"""YOLO training-side hard-negative upweighting round (2026-10-01).

Protocol: docs/coordination/YOLO训练侧困难负样本加权重训计划_20261001.md
The only intervention versus the frozen N3 protocol is duplicating the 158
pooled-OOF false-positive negatives in each outer fold's training list.
"""
