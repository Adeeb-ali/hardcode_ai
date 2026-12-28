PY        ?= $(CURDIR)/.venv/bin/python
VIVADO    ?= vivado
VITIS_RUN ?= vitis-run
BOOTGEN   ?= bootgen
XILINX_HLS_INCLUDE ?= $(dir $(shell which $(VITIS_RUN)))../include
SW        = cd sw &&

.PHONY: venv fetch reference quant qat analysis small hypothesis export csim hls cosim bitstream board clean

venv:
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

fetch:
	$(SW) $(PY) fetch.py

reference:
	$(SW) $(PY) check_reference.py

quant:
	$(SW) $(PY) eval_quant.py

qat:
	$(SW) $(PY) qat.py

analysis:
	$(SW) $(PY) analyze.py

small:
	$(SW) $(PY) test_small.py

hypothesis:
	$(SW) $(PY) hypothesis.py

export:
	$(SW) $(PY) export_hls.py

csim: export
	mkdir -p build/csim
	g++ -O2 -std=c++17 -DFWLLM_TRACE -I$(XILINX_HLS_INCLUDE) -Ibuild/hls_gen \
		hw/hls/fwllm_core.cpp hw/hls/tb_fwllm_core.cpp -o build/csim/tb
	build/csim/tb build/hls_gen/vectors.txt build/hls_gen/trace.txt

hls: export
	mkdir -p build && cd build && STEPS="synth export" $(VITIS_RUN) --mode hls --tcl ../hw/hls/run_hls.tcl

cosim:
	cd build && STEPS="cosim" COSIM_VECTORS=$(CURDIR)/build/hls_gen/vectors.txt $(VITIS_RUN) --mode hls --tcl ../hw/hls/run_hls.tcl

bitstream:
	cd build && $(VIVADO) -mode batch -nojournal -log bitstream.log -source ../hw/vivado/build_bitstream.tcl
	cd build/bitstream && echo 'all:{ [destination_device = pl] fwllm.bit }' > fwllm.bif && \
		$(BOOTGEN) -image fwllm.bif -arch zynqmp -process_bitstream bin -w on
	cp build/bitstream/fwllm.bit.bin board/overlay/

board:
	cp model/weights/tok512.bin build/hls_gen/vectors.txt board/

clean:
	rm -rf build
