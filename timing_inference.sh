python test.py -a AHT -d nga --split full \
  --lambda 0.013 --run-name aht/benchmarking --timing-only

python test.py -a PACT -d nga --split full -g 8 \
  --lambda 0.375 --run-name sar-pact/g8_alpha0.01 --timing-only

python test.py -a PACT_EGH -d nga --split full -g 8 \
  --lambda 0.375 --run-name sar-pact/g8_egh_alpha0.01 --timing-only