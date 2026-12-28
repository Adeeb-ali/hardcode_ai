`timescale 1ns / 1ps

// Shared testbench for designs A, B and C. Feeds one vector per cycle and
// writes y on every cycle; the checker finds the latency and compares.
module tb_matrix;
    parameter N_IN   = 64;
    parameter N_OUT  = 32;
    parameter OW     = 18;
    parameter N_VEC  = 1;
    parameter EXTRA  = 16;
    parameter X_FILE = "x.hex";
    parameter W_FILE = "w.hex";
    parameter Y_FILE = "y.hex";

    reg clk = 1'b0;
    always #2 clk = ~clk;

    reg  [N_IN*8-1:0]  x = 0;
    wire [N_OUT*OW-1:0] y;
    reg  [N_IN*8-1:0]  vec [0:N_VEC-1];

`ifdef GENERAL
    reg        w_en = 1'b0;
    reg  [3:0] w_in = 4'd0;
    reg  [3:0] wts [0:N_IN*N_OUT-1];
    `DUT dut (.clk(clk), .w_en(w_en), .w_in(w_in), .x(x), .y(y));
`else
    `DUT dut (.clk(clk), .x(x), .y(y));
`endif

    integer i, f;
    initial begin
        #200;  // past the 100 ns global set/reset of post-route netlists
        $readmemh(X_FILE, vec);
`ifdef GENERAL
        $readmemh(W_FILE, wts);
        for (i = 0; i < N_IN * N_OUT; i = i + 1) begin
            @(negedge clk);
            w_en = 1'b1;
            w_in = wts[i];
        end
        @(negedge clk);
        w_en = 1'b0;
`endif
        f = $fopen(Y_FILE, "w");
        for (i = 0; i < N_VEC + EXTRA; i = i + 1) begin
            @(negedge clk);
            $fwrite(f, "%h\n", y);
            x = (i < N_VEC) ? vec[i] : {N_IN*8{1'b0}};
        end
        $fclose(f);
        $finish;
    end
endmodule
