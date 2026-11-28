# INT8 Neural Network Inference Accelerator for MNIST Digit Recognition (Verilog, Vivado)

A hardware accelerator for a quantized neural network (784 → 32 → 10 MLP) that recognizes handwritten digits.
The model is trained and quantized to INT8 in Python, then implemented in Verilog with a MAC-based datapath, an FSM
controller, ROM-stored weights and an argmax unit. The RTL is verified **bit-exact** against a Python golden model.

Two architectures are included:

| Version | Description | Cycles per image |
|---|---|---|
| Baseline | 1 MAC unit, neurons computed one after another | 25,577 |
| Parallel | 4 MAC lanes, 4 neurons computed at once in layer 1 | 6,666 (**3.8× faster**) |

Both were simulated in Vivado XSim and synthesized and implemented in Vivado for a Kintex-7 device (`xc7k70tfbv676-1`).

> **Status:** verified in simulation and implemented in Vivado (synthesis + place and route). It has not been run on a physical FPGA board.

---

## Results

| Metric | Baseline (1 MAC) | Parallel (4 MACs) |
|---|---|---|
| Accuracy, Python float model (10,000 test images) | 96.52% | 96.52% |
| Accuracy, INT8 golden model (10,000 test images) | 96.54% | 96.54% |
| Hardware vs. golden model | bit-exact on 100 images (1000/1000 scores, 100/100 predictions) | bit-exact on 100 images (1000/1000 scores, 100/100 predictions) |
| Cycles per image | 25,577 | 6,666 |
| Time per image at 100 MHz | about 256 µs | about 67 µs |
| Throughput at 100 MHz | about 3,900 images/s | about 15,000 images/s |
| LUTs | 276 | 858 |
| Flip-flops | 159 | 523 |
| Block RAM | 9 | 8.5 |
| DSP | 0 | 0 |
| Worst slack at 10 ns clock (setup) | +3.608 ns | +3.522 ns |
| Estimated max frequency (from slack) | about 156 MHz | about 154 MHz |
| Estimated power (Vivado, low confidence) | 0.109 W | 0.099 W |

Target: Xilinx Kintex-7 `xc7k70tfbv676-1`, Vivado 2025.2, 100 MHz clock constraint.

**Notes on reading these numbers**
- The 4-way parallel design is 3.8× faster for about 3.1× the LUTs. The weight memory, controller, layer 2 and argmax are shared, so they are not duplicated.
- Clock speed barely changes because every MAC lane has the same critical path. The speedup comes from computing 4 neurons per pass.
- The speedup is not exactly 4× because layer 2 (360 cycles) and the per-group overhead stay the same.
- Maximum frequency is estimated from the slack at the 10 ns constraint, not measured.
- Power is a Vivado estimate with default switching activity and "Low" confidence.
- Cycle counts were measured in simulation (start to done).

## Architecture

```
          image memory (external, 1-cycle read)
                    |  in_addr (10b) / in_data (INT8)
                    v
 +-------------------------------- nn_top_par --------------------------------+
 |                                                                            |
 |  Layer 1 (layer_par)                                                       |
 |    4 MAC lanes -> ReLU + shift + clip -> hidden memory (32 x 8-bit)        |
 |    weight ROM 6272 x 32b (4 neurons per word), bias ROM 8 x 128b           |
 |                                                  |                         |
 |                                                  v                         |
 |  Layer 2 (layer)                                                           |
 |    1 MAC -> 10 raw scores (24-bit) -> argmax -> digit (4-bit) + done       |
 |    weight ROM 320 x 8b, bias ROM 10 x 32b                                  |
 +----------------------------------------------------------------------------+
```

**Network:** 784 inputs → 32 hidden neurons (ReLU) → 10 outputs → argmax.

**Quantization**
- Weights: symmetric per-layer INT8, scale = max|W| / 127.
- Input pixels: `round(pixel / 255 × 127)`, so 0 to 127.
- Biases: INT32, at the scale of input × weight.
- Between layers: ReLU, right shift by 11, clip to 0..127 (a power-of-two shift keeps the hardware cheap).
- Layer 2 outputs stay as raw accumulators, and the argmax picks the digit.
- Accumulator width: layer 1 needs 20 bits and layer 2 needs 16 bits. The RTL uses 24-bit accumulators.

**Controller (FSM per layer)**

`IDLE → BIAS → LOAD → MAC (784 cycles) → FLUSH → OUT → (next neuron or group) → DONE`

- The ROMs have a 1-cycle read latency, so the MAC enable is delayed by one cycle (`en_d`) to keep each weight aligned with its pixel.
- The FLUSH state waits for the last product still in the pipeline.
- Weights are stored neuron by neuron, so the weight address is a simple running pointer with no multiplier.
- One neuron (or group of neurons) takes 788 cycles: 784 MACs plus 4 overhead cycles.

**Parallel version:** `layer_par` instantiates 4 MAC lanes that share the same input pixel each cycle. The weight ROM is 32 bits wide (4 weights per word), packed by `pack_p4.py`. Layer 1 takes 8 groups × 788 = 6,304 cycles, and layer 2 takes 10 × 36 = 360 cycles.

---

## Repository structure

```
.
├── train_quantize.py     # train float model, quantize to INT8, export hex files, golden model
├── export_hidden.py      # expected layer-1 outputs for testing
├── pack_p4.py            # re-pack layer-1 weights for the 4-lane parallel design
├── constraints.xdc       # 100 MHz clock constraint
├── rtl/
│   ├── mac_unit.v        # signed 8x8 multiply-accumulate with bias load
│   ├── relu_quant.v      # ReLU + right shift + clip to INT8
│   ├── weight_rom.v      # ROM initialized from a hex file ($readmemh)
│   ├── layer.v           # one layer, 1 MAC, FSM controller
│   ├── layer_par.v       # one layer, P parallel MAC lanes
│   ├── argmax.v          # picks the index of the highest score
│   ├── nn_top.v          # full network, baseline
│   └── nn_top_par.v      # full network, 4-way parallel
├── tb/
│   ├── tb_mac.v          # MAC unit test
│   ├── tb_relu.v         # ReLU / shift / clip test
│   ├── tb_rom.v          # weight ROM read test
│   ├── tb_layer1.v       # layer 1 vs. Python hidden activations
│   ├── tb_nn_top.v       # full network, baseline vs. golden model
│   └── tb_nn_par.v       # full network, parallel vs. golden model
├── hex/                  # generated by the Python scripts
└── images/               # screenshots
```

---

## How to reproduce

**1. Python side** (Python 3.12 with `numpy`, `torch`, `torchvision`, `matplotlib`)

```
pip install numpy torch torchvision matplotlib
python train_quantize.py     # trains 20 epochs, quantizes, writes hex/ (MNIST downloads automatically)
python export_hidden.py      # writes hex/expected_hidden.hex
python pack_p4.py            # writes hex/w1_p4.hex and hex/b1_p4.hex
```

`train_quantize.py` prints the float accuracy, the INT8 golden-model accuracy, the shift value and the accumulator bit widths.

**2. Vivado side** (tested with Vivado 2025.2)

1. Create an RTL project (I used `xc7k70tfbv676-1`; any 7-series part works for simulation).
2. Add `rtl/*.v` as design sources, `tb/*.v` as simulation sources, and `constraints.xdc` as a constraint.
3. **Edit the hex folder path.** The testbenches and the default parameters of `nn_top.v` / `nn_top_par.v` use absolute paths such as `C:/Users/RAGUPATHY/vlsi_ai/hex/`. Change them to your own folder, using forward slashes. Synthesis needs absolute paths to find the hex files.
4. Set `tb_nn_par` (or `tb_nn_top`) as the simulation top, run `launch_simulation`, then `run all` in the Tcl console.

Expected output for the parallel design:

```
checked 1000 scores, 0 errors
checked 100 predictions, 0 errors
ALL PARALLEL NETWORK TESTS PASSED
```

5. To synthesize, set `nn_top_par` (or `nn_top`) as the design top and run synthesis and implementation. Check that the Messages tab shows `$readmem data file ... is read successfully` for every hex file.

---

## Verification

- **Unit tests:** `tb_mac` (bias load, signed products including −128 × −128) and `tb_relu` (negative input, shift, clipping) pass. `tb_rom` prints the first weights read from the hex file.
- **System tests:** `tb_nn_top` and `tb_nn_par` run 100 test images through the full network and compare all 10 output scores per image (1000 values) and the predicted digit against the Python integer golden model.
  Both report 0 errors.
- The golden model is plain integer arithmetic in `train_quantize.py`, with the same shifts and clipping as the RTL.

---

## Limitations

- Simulated and implemented in Vivado only, not tested on a physical board.
- No pin constraints were applied, only a clock constraint, so the design is not ready for bitstream generation.
- The 784-byte image memory is outside the accelerator and is modelled in the testbench, so it is not counted in the utilization numbers.
- Power is an estimate and maximum frequency is calculated from slack.
- Hardware was compared bit-exact on 100 test images. The 96.54% accuracy figure comes from running the Python golden model on all 10,000 test images.
- Testbench and `nn_top` paths to the hex files are absolute and must be edited for another machine.

## Possible improvements

- Put the image memory inside the design and add a UART or AXI interface.
- More parallel lanes (8 or 16 neurons at a time) and a study of the area vs. speed trade-off.
- Map the multipliers to DSP blocks and pipeline the MAC to raise the clock frequency.
- Run it on a real FPGA board and measure power.
- Extend to a small convolutional network.

---

## Author

Ragupathy S, B.E. Electronics and Communication Engineering.
