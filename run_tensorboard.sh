#!/bin/bash
echo "Starting TensorBoard on http://localhost:6006"
tensorboard --logdir logs/ --port 6006
