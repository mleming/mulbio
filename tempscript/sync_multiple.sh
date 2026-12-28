#!/bin/bash


for DATASET in 1000_genomes_panels adni mimic_iv
do
	python3 tempscript/sync_drive_subset.py --datasets $DATASET --max-files 10000 --max-gb 50 --mulbio-root /home/matthew_j_leming/mulbio
done
