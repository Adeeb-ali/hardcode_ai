# Board run on the KV260

Kria Ubuntu 24.04 (kernel 6.8.0-1015-xilinx), overlay loaded with `xmutil loadapp fwllm`, PL clock 199,999,998 Hz.

Output of `sudo python3 test_board.py`:

```
224/224 tokens bit-exact
Once upon a time, there was a little girl named Lily. She loved to play in the park with her friends. One day, Lily and her friends were playing in the park. They played with their toys and had lots of fun.
Lily's friend, Tom, came to play. Tom saw Lily and said, "Lily, I want to play with you." Lily was very happy. She asked, "Can I play with your toys?" Tom said, "Yes, I can help you."
Lily smiled and said, "Yes, I can help you." Tom was happy. He said, "Yes, Lily. Let's play with you." Lily and Tom played with the toys and had fun. They played together and had fun.
After a while, Lily and Tom went to the park. They saw a big box of toys and put it in a small hole. They were happy. They played with the toys and had fun. Lily and Tom were happy. They played together and had fun.
generated 301 tokens in 22.8 ms: 13210 tokens/s end to end
position   0:    62.7 us per token,   15947 tokens/s
position  63:    65.7 us per token,   15220 tokens/s
position 255:    75.6 us per token,   13219 tokens/s
position 511:    88.7 us per token,   11279 tokens/s
board power (INA260): idle 3.346 W, running 3.493 W, core adds 0.147 W
```

The 302 token ids generated on the board (start token included) were compared with the greedy output of the
Python integer model (`sw/fwllm/intmodel.py`): 0 mismatches.
