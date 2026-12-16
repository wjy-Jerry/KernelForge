#!/bin/bash
set -eu
python candidate/check.py before
source candidate/local.sh
python candidate/check.py after
