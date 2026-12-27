// Replays a vector file through pe_param and the original tinymac_pe and
// prints one line per vector: "<acc> <ovf> <ref_acc> <ref_ovf>" (hex).
`timescale 1ns/1ps
module tb_pe;
  parameter IN_W = 8, MUL = 0, TRUNC = 0, ACC_W = 20, SAT = 0, PSHIFT = 0, ROUND = 0, B_W = 0, N = 1;
  reg clk = 0, rst_n = 0, clear = 0, en = 0;
  reg [7:0] a = 0, b = 0;
  wire [7:0] ao, bo, rao, rbo;
  wire [ACC_W-1:0] acc;
  wire [19:0] racc;
  wire ovf, rovf;

  pe_param #(.IN_W(IN_W), .MUL(MUL), .TRUNC(TRUNC), .ACC_W(ACC_W), .SAT(SAT), .PSHIFT(PSHIFT), .ROUND(ROUND), .B_W(B_W)) dut (
      .clk(clk), .rst_n(rst_n), .clear(clear), .en(en), .a_in(a), .b_in(b),
      .a_out(ao), .b_out(bo), .acc(acc), .ovf(ovf));
  tinymac_pe ref_pe (
      .clk(clk), .rst_n(rst_n), .clear(clear), .en(en), .a_in(a), .b_in(b),
      .a_out(rao), .b_out(rbo), .acc(racc), .ovf(rovf));

  always #5 clk = ~clk;
  reg [17:0] vec [0:N-1];
  reg [1023:0] fn;
  integer k;
  initial begin
    if (!$value$plusargs("vec=%s", fn)) begin $display("no +vec"); $finish; end
    $readmemh(fn, vec);
    repeat (2) @(posedge clk);
    @(negedge clk) rst_n = 1;
    for (k = 0; k < N; k = k + 1) begin
      @(negedge clk);
      {clear, en, a, b} = vec[k];
      @(posedge clk); #1;
      $display("%h %h %h %h", acc, ovf, racc, rovf);
    end
    $finish;
  end
endmodule
