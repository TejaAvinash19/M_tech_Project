`timescale 1ns/1ps

module tb_rppg_frame;
    reg clk = 1'b0;
    reg reset_n = 1'b0;
    reg frame_start = 1'b0;
    reg pixel_valid = 1'b0;
    reg [11:0] red = 12'd0;
    reg [11:0] green = 12'd0;
    reg [11:0] blue = 12'd0;
    reg frame_end = 1'b0;
    wire busy;
    wire done;
    wire result_valid;
    wire error;
    wire [11:0] mean_red;
    wire [11:0] mean_green;
    wire [11:0] mean_blue;
    reg [11:0] red12 = 12'd0;
    reg [11:0] green12 = 12'd0;
    reg [11:0] blue12 = 12'd0;
    wire skin12;

    rppg_frame_top dut (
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

    skin_mask #(.BIT_DEPTH(12)) mask12 (
        .red(red12),
        .green(green12),
        .blue(blue12),
        .skin(skin12)
    );

    always #5 clk = ~clk;
    initial begin
        #100000;
        $display("FAIL: simulation timeout");
        $fatal(1);
    end

    task send_pixel;
        input [11:0] r;
        input [11:0] g;
        input [11:0] b;
        input valid;
        input last;
        begin
            @(negedge clk);
            red = r;
            green = g;
            blue = b;
            pixel_valid = valid;
            frame_end = last;
            @(negedge clk);
            pixel_valid = 1'b0;
            frame_end = 1'b0;
        end
    endtask

    initial begin
        repeat (2) @(negedge clk);
        reset_n = 1'b1;

        red = 12'd150;
        green = 12'd100;
        blue = 12'd30;
        #1;
        if (dut.accumulator.mask_inst.skin !== 1'b1) begin
            $display("FAIL: valid skin color was rejected");
            $fatal(1);
        end
        red = 12'd95;
        green = 12'd100;
        blue = 12'd30;
        #1;
        if (dut.accumulator.mask_inst.skin !== 1'b0) begin
            $display("FAIL: strict red threshold was not enforced");
            $fatal(1);
        end
        red12 = 12'd2400;
        green12 = 12'd1600;
        blue12 = 12'd480;
        #1;
        if (skin12 !== 1'b1) begin
            $display("FAIL: valid 12-bit skin color was rejected");
            $fatal(1);
        end
        red12 = 12'd1520;
        #1;
        if (skin12 !== 1'b0) begin
            $display("FAIL: scaled 12-bit threshold was not enforced");
            $fatal(1);
        end

        @(negedge clk);
        frame_start = 1'b1;
        @(negedge clk);
        frame_start = 1'b0;
        send_pixel(8'd150, 8'd100, 8'd30, 1'b1, 1'b0);
        send_pixel(8'd30, 8'd20, 8'd10, 1'b1, 1'b0);
        send_pixel(8'd160, 8'd120, 8'd40, 1'b1, 1'b1);
        if (!busy || done) begin
            $display("FAIL: divider busy/done handshake incorrect");
            $fatal(1);
        end
        wait(done);
        #1;
        if (!done || !result_valid || error ||
            mean_red != 12'd155 || mean_green != 12'd110 || mean_blue != 12'd35) begin
            $display("FAIL: frame means or completion status incorrect");
            $fatal(1);
        end

        @(negedge clk);
        frame_start = 1'b1;
        @(negedge clk);
        frame_start = 1'b0;
        send_pixel(8'd30, 8'd20, 8'd10, 1'b1, 1'b1);
        wait(done);
        #1;
        if (!done || result_valid || !error) begin
            $display("FAIL: zero-skin frame was not rejected");
            $fatal(1);
        end

        $display("PASS: skin mask and RGB frame accumulator");
        $finish;
    end
endmodule
