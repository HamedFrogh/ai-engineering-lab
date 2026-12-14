# Data

`tinyshakespeare.txt` is the Tiny Shakespeare corpus (about 1 MB of plays by William Shakespeare, public
domain), as collected by Andrej Karpathy for char-rnn. Project 07 pretrained the base model on it; here it
supplies the words for the fine-tuning tasks, the speaker names used as DPO prompts, and a held-out slice
(the last 10%) for measuring how much general skill each fine-tune keeps.
