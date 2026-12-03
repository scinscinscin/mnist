NODE_OPTIONS="--max-old-space-size=4096" tsx examples/pos/pos_lstm.ts --parallel=4 --max-epochs=10 --benchmark-every=1
NODE_OPTIONS="--max-old-space-size=4096" tsx examples/pos/pos_lstm.ts --with-attention --parallel=4 --max-epochs=10 --benchmark-every=1
NODE_OPTIONS="--max-old-space-size=4096" tsx examples/pos/pos_bilstm.ts --parallel=4 --max-epochs=10 --benchmark-every=1
NODE_OPTIONS="--max-old-space-size=4096" tsx examples/pos/pos_bilstm.ts --with-attention --parallel=4 --max-epochs=10 --benchmark-every=1
NODE_OPTIONS="--max-old-space-size=4096" tsx examples/pos/pos_gru.ts --parallel=4 --max-epochs=10 --benchmark-every=1
NODE_OPTIONS="--max-old-space-size=4096" tsx examples/pos/pos_gru.ts --with-attention --parallel=4 --max-epochs=10 --benchmark-every=1
NODE_OPTIONS="--max-old-space-size=4096" tsx examples/pos/pos_transformers.ts --parallel=4 --max-epochs=10 --benchmark-every=1
