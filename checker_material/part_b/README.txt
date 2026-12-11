Part (b): how it is run and scored, and the two scripts

How part (b) is run
  python mmnn_b.py <input_path> <output_path>
  input_path is the synthetic_binary directory of the dataset archive. There is
  no param.txt: you choose the architecture, lambdas, learning rate, epochs,
  batch size, warm-up, freezing rule and so on yourself. The hidden activation
  is always tanh. The run is killed at 10 minutes of wall-clock time, measured
  from process start, so stop and write your files before that.
  For grading, input_path holds a HIDDEN train.npz and public_test.npz, generated
  in the same way as the released data but with another random seed, and the
  labelling of the cells may differ. Your program must learn everything from the
  data it is given, starting from random initial weights that are not computed
  from the data. Weights fixed in advance will not work.

What you write
  w_1.npy ... w_L.npy   one per layer, shape (inputs + 1) x units, bias in row 0
  my_params.txt         11 lines, same order as the part (a) param.txt. We rebuild
                        your network from line 3 (the architecture, starting with
                        10 and ending with 1) and line 6 (must be 1, tanh).

How it is scored
  We rebuild your network from the weight files and lines 3 and 6 of
  my_params.txt, predict +1 where f >= 0 and -1 where f < 0 on the hidden test
  set (20,000 rows, generated together with the hidden training set), and compute
    M  the number of misclassified examples
    K  the number of non-zero entries over all weight files, biases included
    S  = M + K, to be minimised (relative grading: the lower S, the more marks)
  For comparison, the part (a) example network (example_long_run) has M = 33,
  K = 444, S = 477 on the released public test set, and the same configuration
  trained on the hidden data scores S = 492 on the hidden test set.

forward_pass.py   (the forward pass we use in grading)
  python forward_pass.py <your_output_dir> <your_output_dir>/my_params.txt <path>/synthetic_binary/public_test.npz [predictions.npy]
  Prints M, K and S for any data file with labels, and saves the predictions
  (+1 / -1) if you give a fourth argument.

check_part_b.py   (keep it next to forward_pass.py)
  python check_part_b.py <your_output_dir> <path>/synthetic_binary
  Checks your file names, my_params.txt and the weight shapes, and prints M, K
  and S on the public test set. It does not time your run.
