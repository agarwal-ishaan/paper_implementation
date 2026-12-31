# Plan: Speculative Decoding

Tests come before code in every step.

1. **GPT-2 from scratch**: logits match a tiny random Hugging Face GPT-2.
2. **KV cache**: feeding tokens in pieces matches feeding them at once; rollback leaves no trace.
3. **Plain decoding**: cached and uncached greedy decoding give identical tokens.
4. **`verify`**: always accepts when `p == q`, never accepts a token the target rules out, and
   produces tokens distributed as `p` even when `q` is very different.
5. **Speculative loop**: same greedy output as plain decoding for a bad, a perfect and a random
   draft; same sampling distribution as the target; exact token count; correct bookkeeping.
6. **Speed formulas**: reproduce rows from the paper's Tables 1 and 4.
7. **Benchmarks** on real models: correctness first, then speed, acceptance rate and `gamma` sweep.
8. **Notebook and README**, then add the row to the top-level README.
