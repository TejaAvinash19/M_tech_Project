// Camera-independent top for validating skin masking and frame RGB averaging.
module rppg_frame_top #(
    parameter BIT_DEPTH = 8
) (
    input wire clk,
    input wire reset_n,
    input wire frame_start,
    input wire pixel_valid,
    input wire [11:0] red,
    input wire [11:0] green,
    input wire [11:0] blue,
    input wire frame_end,
    output wire busy,
    output wire done,
    output wire result_valid,
    output wire error,
    output wire [11:0] mean_red,
    output wire [11:0] mean_green,
    output wire [11:0] mean_blue
);
    rgb_frame_accumulator #(.BIT_DEPTH(BIT_DEPTH)) accumulator (
        .clk(clk),
        .reset_n(reset_n),
        .frame_start(frame_start),
        .pixel_valid(pixel_valid),
        .red(red),
        .green(green),
        .blue(blue),
        .frame_end(frame_end),
        .busy(busy),
        .done(done),
        .result_valid(result_valid),
        .error(error),
        .mean_red(mean_red),
        .mean_green(mean_green),
        .mean_blue(mean_blue)
    );
endmodule
