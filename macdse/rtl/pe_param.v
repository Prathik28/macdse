/*
 * Parameterized TinyMAC PE for arithmetic exploration (drop-in port list).
 *
 *   IN_W   precision of operand a: keeps its top IN_W bits (truncation). 2..8.
 *   B_W    precision of operand b (0 = same as IN_W). 2..8. The product is shifted
 *          back by (8-IN_W)+(8-B_W), so magnitudes stay comparable across settings.
 *   MUL    0 = exact '*' operator, 1 = explicit Baugh-Wooley AND array,
 *          2 = radix-4 Booth (b is recoded into ceil(B_W/2) signed digits)
 *   TRUNC  MUL=1: drop partial-product columns below this weight and
 *          add a constant 2^(TRUNC-1) compensation. 0 = exact array.
 *          MUL=2: drop the TRUNC lowest Booth rows (b is effectively rounded to a
 *          multiple of 4^TRUNC); no constant needed.
 *   ACC_W  accumulator width, >= 16
 *   SAT    0 = wrap on overflow (as TinyMAC), 1 = saturate
 *   ROUND  1 = round to nearest instead of truncating: each operand (when its
 *          width < 8, saturating at 127) and the product shift (when PSHIFT > 0)
 *   PSHIFT product is arithmetic-shifted right by this many bits before it is
 *          accumulated (drops low bits so the accumulator can be narrower);
 *          the accumulator then holds the true sum / 2^PSHIFT. Needs
 *          ACC_W >= 16 - PSHIFT (for IN_W = 8).
 *
 * Defaults reproduce src/tinymac_pe.v exactly (checked in simulation).
 * SPDX-License-Identifier: Apache-2.0
 */
`default_nettype none

module pe_param #(
    parameter IN_W  = 8,
    parameter MUL   = 0,
    parameter TRUNC = 0,
    parameter ACC_W = 20,
    parameter SAT   = 0,
    parameter PSHIFT = 0,
    parameter ROUND = 0,
    parameter B_W   = 0
) (
    input  wire             clk,
    input  wire             rst_n,
    input  wire             clear,
    input  wire             en,
    input  wire [7:0]       a_in,
    input  wire [7:0]       b_in,
    output reg  [7:0]       a_out,
    output reg  [7:0]       b_out,
    output reg  [ACC_W-1:0] acc,
    output reg              ovf
);

  localparam BW   = (B_W == 0) ? IN_W : B_W;
  localparam SH   = (8 - IN_W) + (8 - BW);
  localparam COMP = (TRUNC > 0) ? (1 << (TRUNC - 1)) : 0;
  localparam signed [31:0] RSH = (ROUND != 0 && PSHIFT > 0) ? (1 << (PSHIFT - 1)) : 0;

  // optional round-to-nearest of each operand before its low bits are dropped
  localparam OPRND_A = (ROUND != 0 && IN_W < 8);
  localparam OPRND_B = (ROUND != 0 && BW < 8);
  localparam signed [8:0] RADD9_A = OPRND_A ? (1 << (7 - IN_W)) : 0;
  localparam signed [8:0] RADD9_B = OPRND_B ? (1 << (7 - BW)) : 0;
  wire signed [8:0] a_s9 = $signed({a_in[7], a_in}) + RADD9_A;
  wire signed [8:0] b_s9 = $signed({b_in[7], b_in}) + RADD9_B;
  wire signed [7:0] a_use = OPRND_A ? ((a_s9 > 9'sd127) ? 8'sd127 : a_s9[7:0]) : a_in;
  wire signed [7:0] b_use = OPRND_B ? ((b_s9 > 9'sd127) ? 8'sd127 : b_s9[7:0]) : b_in;
  wire signed [IN_W-1:0] a_q = a_use[7 -: IN_W];
  wire signed [BW-1:0]   b_q = b_use[7 -: BW];

  // ---- multiplier variants (all give a signed 16-bit product) ----
  wire signed [15:0] prod_exact = a_q * b_q;

  reg signed [15:0] prod_arr;
  integer i, j;
  always @* begin
    prod_arr = 16'sd0;
    for (i = 0; i < IN_W; i = i + 1)
      for (j = 0; j < BW; j = j + 1)
        if (i + j >= TRUNC) begin
          if ((i == IN_W - 1) ^ (j == BW - 1))
            prod_arr = prod_arr - ((a_q[i] & b_q[j]) << (i + j));
          else
            prod_arr = prod_arr + ((a_q[i] & b_q[j]) << (i + j));
        end
    prod_arr = prod_arr + COMP;
  end

  // ---- radix-4 Booth (MUL == 2): row k has digit d = -2*b[2k+1] + b[2k] + b[2k-1] ----
  localparam NR = (BW + 1) / 2;
  reg [2*NR:0] bx;                       // bx[i] = bit i-1 of b (bx[0] = 0), sign-extended
  reg signed [15:0] prod_bth;
  wire signed [15:0] a_ext = a_q;
  integer jj, kk;
  reg b2_, b1_, b0_, one_, two_, neg_;
  reg [15:0] x_, t_;
  always @* begin
    bx[0] = 1'b0;
    for (jj = 0; jj < 2 * NR; jj = jj + 1)
      bx[jj + 1] = (jj < BW) ? b_q[jj] : b_q[BW - 1];
    prod_bth = 16'sd0;
    for (kk = TRUNC; kk < NR; kk = kk + 1) begin
      b2_ = bx[2 * kk + 2]; b1_ = bx[2 * kk + 1]; b0_ = bx[2 * kk];
      one_ = b1_ ^ b0_;
      two_ = (b2_ & ~b1_ & ~b0_) | (~b2_ & b1_ & b0_);
      neg_ = b2_ & ~(b1_ & b0_);
      x_ = one_ ? a_ext : (two_ ? (a_ext <<< 1) : 16'sd0);
      t_ = (x_ ^ {16{neg_}}) << (2 * kk);
      prod_bth = prod_bth + t_ + ((neg_ ? 16'd1 : 16'd0) << (2 * kk));
    end
  end

  wire signed [15:0]      prod     = (MUL == 0) ? prod_exact : ((MUL == 1) ? prod_arr : prod_bth);
  wire signed [31:0]      prod_w   = prod;
  wire signed [31:0]      prod_s32 = ((prod_w <<< SH) + RSH) >>> PSHIFT;
  wire signed [ACC_W-1:0] prod_sh  = prod_s32[ACC_W-1:0];

  // ---- accumulate: ACC_W+1 bit exact sum, then wrap or saturate ----
  wire signed [ACC_W:0] sum_w   = $signed({acc[ACC_W-1], acc}) + $signed({prod_sh[ACC_W-1], prod_sh});
  wire                  add_ovf = sum_w[ACC_W] != sum_w[ACC_W-1];
  wire [ACC_W-1:0]      acc_max = {1'b0, {(ACC_W - 1){1'b1}}};
  wire [ACC_W-1:0]      acc_min = {1'b1, {(ACC_W - 1){1'b0}}};
  wire [ACC_W-1:0]      acc_nxt = (SAT != 0 && add_ovf) ? (sum_w[ACC_W] ? acc_min : acc_max)
                                                         : sum_w[ACC_W-1:0];

  always @(posedge clk) begin
    if (!rst_n) begin
      a_out <= 8'h00;
      b_out <= 8'h00;
      acc   <= {ACC_W{1'b0}};
      ovf   <= 1'b0;
    end else begin
      a_out <= a_in;
      b_out <= b_in;
      ovf   <= 1'b0;
      if (clear) begin
        acc <= {ACC_W{1'b0}};
      end else if (en) begin
        acc <= acc_nxt;
        ovf <= add_ovf;
      end
    end
  end

endmodule
