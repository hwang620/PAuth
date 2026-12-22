// Synchronous reference logic. External gates select three equal-length windows.
// Inputs edge_pulse, wake, done and tick_us are one-clock strobes.
module pauth_compare(
    input [15:0] c1, c2, c3,
    input [11:0] target_q,
    output accept
);
    wire [31:0] a = c1 * c1;
    wire [31:0] b = c2 * c2;
    wire [31:0] c = c3 * c3;
    wire [43:0] measured = {4'b0, (b-a), 8'b0};
    wire [43:0] expected = target_q * (c-b);
    wire [43:0] diff = (measured >= expected) ? measured-expected : expected-measured;
    wire [46:0] five_diff = {diff, 2'b00} + diff;
    assign accept = (c1 != 0 && c1 < c2 && c2 < c3 && target_q != 0 &&
                     five_diff <= expected);
endmodule

module pauth_tag(
    input clk, reset, wake, tick_us,
    input [1:0] slot,            // 0 for idle, 1..3 for integration
    input edge_pulse, done,     // done follows the last counted edge
    input [11:0] target_q,      // stable on wake
    input exhausted,
    input committed,            // persistence controller has committed the new state
    output reg commit_req,
    output reg ack, reject
);
    reg [15:0] c1, c2, c3;
    reg [14:0] time_us;
    reg [11:0] q;
    reg active, overflow;
    wire valid;
    pauth_compare check(c1, c2, c3, q, valid);
    always @(posedge clk) begin
        ack <= 0;
        reject <= 0;
        if (reset) begin
            active <= 0;
            commit_req <= 0;
            time_us <= 0;
            overflow <= 0;
            c1 <= 0;
            c2 <= 0;
            c3 <= 0;
            q <= 0;
        end else if (commit_req) begin
            if (committed) begin
                commit_req <= 0;
                ack <= 1;
            end
        end else if (active) begin
            if (tick_us && time_us == 24000) begin
                reject <= 1;
                active <= 0;
            end else if (done) begin
                active <= 0;
                if (valid && !overflow && (time_us != 0 || tick_us))
                    commit_req <= 1;
                else
                    reject <= 1;
            end else begin
                if (tick_us) time_us <= time_us + 1'b1;
                if (edge_pulse) begin
                    case (slot)
                        1: if (&c1) overflow <= 1; else c1 <= c1 + 1'b1;
                        2: if (&c2) overflow <= 1; else c2 <= c2 + 1'b1;
                        3: if (&c3) overflow <= 1; else c3 <= c3 + 1'b1;
                        default: ;
                    endcase
                end
            end
        end else if (wake) begin
            active <= !exhausted;
            reject <= exhausted;
            q <= target_q;
            time_us <= 0;
            overflow <= 0;
            c1 <= 0;
            c2 <= 0;
            c3 <= 0;
        end
    end
endmodule
