#!/bin/bash
# Usage: bash download_data.sh
set -e
cd "$(dirname "$0")"
mkdir -p data
wget -O data/telco_churn.csv https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
