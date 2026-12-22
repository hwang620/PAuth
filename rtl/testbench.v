module testbench;
    reg [15:0] a,b,c;
    reg [11:0] q;
    wire ok;
    pauth_compare comb(a,b,c,q,ok);
    reg clk, reset, wake, tick, pulse, done, exhausted, committed;
    reg [1:0] slot;
    wire request, ack, reject;
    pauth_tag dut(clk,reset,wake,tick,slot,pulse,done,q,exhausted,committed,
                  request,ack,reject);
    integer fd, count, expected, n;
    task step;
        begin #1 clk=1; #1 clk=0; end
    endtask
    initial begin
        clk=0; reset=1; wake=0; tick=0; pulse=0; done=0; slot=0;
        exhausted=0; committed=0;
        step; reset=0;
        fd=$fopen("vectors.txt","r");
        if (!fd) $fatal(1,"missing vectors");
        count=0;
        while (!$feof(fd)) begin
            n=$fscanf(fd,"%d %d %d %d %d\n",a,b,c,q,expected);
            if (n==5) begin
                #1;
                if (ok !== expected[0]) $fatal(1,"comparison %d",count);
                count=count+1;
            end else if (!$feof(fd)) $fatal(1,"bad vector");
        end
        $fclose(fd);
        if (count<1000) $fatal(1,"too few vectors");
        // End-to-end test with pulse strobes from the sampled detector.
        fd=$fopen("pulses.txt","r");
        if (!fd) $fatal(1,"missing pulses");
        n=$fscanf(fd,"%d %d %d %d\n",q,a,b,c);
        if (n!=4) $fatal(1,"pulse header");
        wake=1; step; wake=0;
        tick=1; repeat(22040) step; tick=0;
        while (!$feof(fd)) begin
            n=$fscanf(fd,"%d %d\n",slot,pulse);
            if (n==2) step;
            else if (!$feof(fd)) $fatal(1,"pulse data");
        end
        $fclose(fd);
        if ({dut.c1,dut.c2,dut.c3} !== {a,b,c}) $fatal(1,"pulse counts");
        pulse=0; done=1; step; done=0;
        if ({request,ack,reject}!==3'b100) $fatal(1,"detector verdict");
        committed=1; step; committed=0;
        if (!ack) $fatal(1,"detector ACK");
        $display("Detector counts: %0d %0d %0d",a,b,c);
        // 3:4:5 has SDR 7/9.
        q=199; wake=1; step; wake=0;
        tick=1; repeat(24000) step; tick=0;
        pulse=1;
        slot=1; repeat(3) step;
        slot=2; repeat(4) step;
        slot=3; repeat(5) step;
        pulse=0; done=1; step; done=0;
        if ({request,ack,reject}!==3'b100) $fatal(1,"commit");
        step;
        if ({request,ack}!==2'b10) $fatal(1,"early ACK");
        committed=1; step; committed=0;
        if ({request,ack}!==2'b01) $fatal(1,"missing ACK");
        wake=1; step; wake=0;
        tick=1; repeat(24001) step; tick=0;
        if ({reject,ack,request}!==3'b100) $fatal(1,"watchdog");
        exhausted=1; wake=1; step;
        if ({reject,ack,request}!==3'b100) $fatal(1,"wraparound");
        $display("PASS: %0d vectors and session controller",count);
        $finish;
    end
endmodule
