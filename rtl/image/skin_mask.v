// Combinational 8/12-bit RGB skin-pixel mask using the paper's strict thresholds.
module skin_mask #(
    parameter BIT_DEPTH = 8
) (
    input wire [11:0] red,
    input wire [11:0] green,
    input wire [11:0] blue,
    output wire skin
);
    localparam [11:0] RED_THRESHOLD = (BIT_DEPTH == 12) ? 12'd1520 : 12'd95;
    localparam [11:0] GREEN_THRESHOLD = (BIT_DEPTH == 12) ? 12'd640 : 12'd40;
    localparam [11:0] BLUE_THRESHOLD = (BIT_DEPTH == 12) ? 12'd320 : 12'd20;
    localparam [11:0] DIFFERENCE_THRESHOLD =
        (BIT_DEPTH == 12) ? 12'd240 : 12'd15;

    wire [11:0] maximum;
    wire [11:0] minimum;
    wire [11:0] red_green_difference;

    assign maximum = (red >= green && red >= blue) ? red :
                     (green >= blue) ? green : blue;
    assign minimum = (red <= green && red <= blue) ? red :
                     (green <= blue) ? green : blue;
    assign red_green_difference = (red >= green) ? red - green : green - red;

    assign skin = (red > RED_THRESHOLD) &&
                  (green > GREEN_THRESHOLD) &&
                  (blue > BLUE_THRESHOLD) &&
                  ((maximum - minimum) > DIFFERENCE_THRESHOLD) &&
                  (red_green_difference > DIFFERENCE_THRESHOLD) &&
                  (red > green) &&
                  (red > blue);
endmodule
