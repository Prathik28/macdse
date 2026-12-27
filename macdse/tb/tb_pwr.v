// Gate-level activity run: replays a vector file through the synthesized
// pe_param netlist (sky130 cell models), dumps a VCD of the top-level nets
// and prints acc every cycle so the netlist can be checked against the model.
// Compile with -DACC_W=<width> -DFUNCTIONAL. 20 MHz clock (50 ns).
`timescale 1ns/1ps
module tb_pwr;
  parameter N = 1;
  reg clk = 0, rst_n = 0, clear = 0, en = 0;
  reg [7:0] a = 0, b = 0;
  wire [7:0] ao, bo;
  wire [`ACC_W-1:0] acc;
  wire ovf;
  pe_param dut (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en), .a_in(a), .b_in(b),
                .a_out(ao), .b_out(bo), .acc(acc), .ovf(ovf));
  always #25 clk = ~clk;
  reg [17:0] vec [0:N-1];
  reg [1023:0] fn, vcdfn, outfn;
  integer k, fo;
  initial begin
    if (!$value$plusargs("vec=%s", fn) || !$value$plusargs("vcd=%s", vcdfn) ||
        !$value$plusargs("out=%s", outfn)) begin $display("missing plusargs"); $finish; end
    $readmemh(fn, vec);
    fo = $fopen(outfn, "w");
    $dumpfile(vcdfn);
    $dumpvars(1, dut);
    repeat (2) @(posedge clk);
    @(negedge clk) rst_n = 1;
    for (k = 0; k < N; k = k + 1) begin
      @(negedge clk);
      {clear, en, a, b} = vec[k];
      @(posedge clk); #1;
      $fdisplay(fo, "%h %h", acc, ovf);
    end
    $fclose(fo);
    $finish;
  end
endmodule
