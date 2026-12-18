#!/bin/bash
# Three rounds of 28 minutes; the last one lowers the learning rate to zero and writes weights.pt.
cd "$(dirname "$0")"
for last in 0 0 1; do python train.py 28 $last || exit 1; done
