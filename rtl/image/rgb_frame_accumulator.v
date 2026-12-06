// Accumulates valid skin pixels and emits per-frame integer RGB means.
// Reset is active-low asynchronous. frame_start begins a frame; frame_end closes it.
module rgb_frame_accumulator #(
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
    output reg busy,
    output reg done,
    output reg result_valid,
    output reg error,
    output reg [11:0] mean_red,
    output reg [11:0] mean_green,
    output reg [11:0] mean_blue
);
    localparam [2:0] IDLE = 3'd0;
    localparam [2:0] BUSY = 3'd1;
    localparam [2:0] DIVIDE = 3'd2;
    localparam [2:0] DONE = 3'd3;
    localparam [2:0] ERROR = 3'd4;

    reg [2:0] state;
    reg [31:0] sum_red;
    reg [31:0] sum_green;
    reg [31:0] sum_blue;
    reg [15:0] pixel_count;
    reg [31:0] remainder_red;
    reg [31:0] remainder_green;
    reg [31:0] remainder_blue;
    wire skin;
    wire accepted_pixel;
    wire [32:0] next_sum_red;
    wire [32:0] next_sum_green;
    wire [32:0] next_sum_blue;
    wire [16:0] next_pixel_count;

    skin_mask #(.BIT_DEPTH(BIT_DEPTH)) mask_inst (
        .red(red),
        .green(green),
        .blue(blue),
        .skin(skin)
    );

    assign accepted_pixel = pixel_valid && skin;
    assign next_sum_red = {1'b0, sum_red} +
                          (accepted_pixel ? {21'd0, red} : 33'd0);
    assign next_sum_green = {1'b0, sum_green} +
                            (accepted_pixel ? {21'd0, green} : 33'd0);
    assign next_sum_blue = {1'b0, sum_blue} +
                           (accepted_pixel ? {21'd0, blue} : 33'd0);
    assign next_pixel_count = {1'b0, pixel_count} +
                              (accepted_pixel ? 17'd1 : 17'd0);

    always @(posedge clk or negedge reset_n) begin
        if (!reset_n) begin
            state <= IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            result_valid <= 1'b0;
            error <= 1'b0;
            sum_red <= 32'd0;
            sum_green <= 32'd0;
            sum_blue <= 32'd0;
            pixel_count <= 16'd0;
            remainder_red <= 32'd0;
            remainder_green <= 32'd0;
            remainder_blue <= 32'd0;
            mean_red <= 12'd0;
            mean_green <= 12'd0;
            mean_blue <= 12'd0;
        end else begin
            done <= 1'b0;

            case (state)
                IDLE, DONE, ERROR: begin
                    busy <= 1'b0;
                    if (frame_start) begin
                        sum_red <= 32'd0;
                        sum_green <= 32'd0;
                        sum_blue <= 32'd0;
                        pixel_count <= 16'd0;
                        remainder_red <= 32'd0;
                        remainder_green <= 32'd0;
                        remainder_blue <= 32'd0;
                        mean_red <= 12'd0;
                        mean_green <= 12'd0;
                        mean_blue <= 12'd0;
                        result_valid <= 1'b0;
                        error <= 1'b0;
                        busy <= 1'b1;
                        state <= BUSY;
                    end
                end

                BUSY: begin
                    if (next_sum_red[32] || next_sum_green[32] ||
                        next_sum_blue[32] || next_pixel_count[16]) begin
                        busy <= 1'b0;
                        done <= 1'b1;
                        result_valid <= 1'b0;
                        error <= 1'b1;
                        state <= ERROR;
                    end else begin
                        sum_red <= next_sum_red[31:0];
                        sum_green <= next_sum_green[31:0];
                        sum_blue <= next_sum_blue[31:0];
                        pixel_count <= next_pixel_count[15:0];

                        if (frame_end) begin
                            if (next_pixel_count == 17'd0) begin
                                busy <= 1'b0;
                                done <= 1'b1;
                                result_valid <= 1'b0;
                                error <= 1'b1;
                                state <= ERROR;
                            end else begin
                                busy <= 1'b1;
                                remainder_red <= next_sum_red[31:0];
                                remainder_green <= next_sum_green[31:0];
                                remainder_blue <= next_sum_blue[31:0];
                                state <= DIVIDE;
                            end
                        end
                    end
                end

                DIVIDE: begin
                    if ((remainder_red < {16'd0, pixel_count}) &&
                        (remainder_green < {16'd0, pixel_count}) &&
                        (remainder_blue < {16'd0, pixel_count})) begin
                        busy <= 1'b0;
                        done <= 1'b1;
                        result_valid <= 1'b1;
                        error <= 1'b0;
                        state <= DONE;
                    end else begin
                        if (remainder_red >= {16'd0, pixel_count}) begin
                            remainder_red <= remainder_red - {16'd0, pixel_count};
                            mean_red <= mean_red + 12'd1;
                        end
                        if (remainder_green >= {16'd0, pixel_count}) begin
                            remainder_green <= remainder_green - {16'd0, pixel_count};
                            mean_green <= mean_green + 12'd1;
                        end
                        if (remainder_blue >= {16'd0, pixel_count}) begin
                            remainder_blue <= remainder_blue - {16'd0, pixel_count};
                            mean_blue <= mean_blue + 12'd1;
                        end
                    end
                end

                default: begin
                    busy <= 1'b0;
                    done <= 1'b1;
                    result_valid <= 1'b0;
                    error <= 1'b1;
                    state <= ERROR;
                end
            endcase
        end
    end
endmodule
