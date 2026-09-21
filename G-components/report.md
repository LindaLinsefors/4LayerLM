# Decomposition G: top-5 component mean CI per matrix

Decomposition **G** = `p-47de0001` (C's recipe on Linda's own pretrain `t-freqtest47`). Mean CI = sample mean causal importance per component over the 4,000 cached Pile rows (2.05M tokens), from `coci-heatmaps/hide/cache/coci_G.npz`; forward uses freqtest47's exact learned RoPE spectrum = G's training-time forward (no caveat).

Each row lists the five largest per-component mean CIs of that matrix (component ids in parentheses). Cell shading is linear in mean CI, white at 0 → dark blue at 1.

<table style="border-collapse:collapse;font-size:90%"><tr><th style="padding:3px 8px;border:1px solid #999;background:#ddd;color:#000">Matrix</th><th style="padding:3px 8px;border:1px solid #999;background:#ddd;color:#000">1st</th><th style="padding:3px 8px;border:1px solid #999;background:#ddd;color:#000">2nd</th><th style="padding:3px 8px;border:1px solid #999;background:#ddd;color:#000">3rd</th><th style="padding:3px 8px;border:1px solid #999;background:#ddd;color:#000">4th</th><th style="padding:3px 8px;border:1px solid #999;background:#ddd;color:#000">5th</th></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.0.attn.q_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(11,50,109);color:#ffffff;text-align:right">0.9893 (216)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(238,241,245);color:#000000;text-align:right">0.06954 (344)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(243,245,248);color:#000000;text-align:right">0.04746 (213)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(246,247,249);color:#000000;text-align:right">0.03809 (279)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(247,248,250);color:#000000;text-align:right">0.03308 (330)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.0.attn.k_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(8,48,107);color:#ffffff;text-align:right">0.9992 (280)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(233,237,242);color:#000000;text-align:right">0.08716 (536)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(234,238,243);color:#000000;text-align:right">0.08415 (217)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(237,240,245);color:#000000;text-align:right">0.07086 (413)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(244,246,249);color:#000000;text-align:right">0.04274 (534)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.0.attn.v_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(214,221,231);color:#000000;text-align:right">0.1642 (149)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(223,228,236);color:#000000;text-align:right">0.1294 (184)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(223,228,236);color:#000000;text-align:right">0.1281 (404)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(234,238,243);color:#000000;text-align:right">0.08369 (148)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(240,242,246);color:#000000;text-align:right">0.06235 (450)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.0.attn.o_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(20,58,114);color:#ffffff;text-align:right">0.9526 (404)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(216,223,232);color:#000000;text-align:right">0.157 (450)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(223,228,236);color:#000000;text-align:right">0.1308 (424)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(228,232,239);color:#000000;text-align:right">0.1104 (399)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(239,242,246);color:#000000;text-align:right">0.06341 (184)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.0.mlp.c_fc</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(9,48,107);color:#ffffff;text-align:right">0.9977 (1601)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(142,160,187);color:#000000;text-align:right">0.4583 (858)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(154,170,194);color:#000000;text-align:right">0.4088 (1039)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(227,231,238);color:#000000;text-align:right">0.1151 (2445)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(232,236,241);color:#000000;text-align:right">0.09278 (1838)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.0.mlp.down_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(10,50,108);color:#ffffff;text-align:right">0.9927 (1039)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(12,51,109);color:#ffffff;text-align:right">0.9839 (1601)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(232,235,241);color:#000000;text-align:right">0.09442 (2420)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(234,237,242);color:#000000;text-align:right">0.08521 (2445)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(235,239,243);color:#000000;text-align:right">0.07921 (2435)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.1.attn.q_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(18,56,113);color:#ffffff;text-align:right">0.9611 (728)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(233,237,242);color:#000000;text-align:right">0.08892 (518)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(241,243,247);color:#000000;text-align:right">0.05621 (343)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(244,245,248);color:#000000;text-align:right">0.04622 (128)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(253,253,254);color:#000000;text-align:right">0.007793 (194)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.1.attn.k_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(8,48,107);color:#ffffff;text-align:right">0.9986 (664)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(179,191,209);color:#000000;text-align:right">0.3082 (470)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(242,244,247);color:#000000;text-align:right">0.05446 (614)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(247,248,250);color:#000000;text-align:right">0.03324 (87)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(247,248,250);color:#000000;text-align:right">0.0326 (195)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.1.attn.v_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(189,200,215);color:#000000;text-align:right">0.2671 (609)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(206,214,226);color:#000000;text-align:right">0.1965 (251)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(231,235,241);color:#000000;text-align:right">0.09681 (621)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(236,239,244);color:#000000;text-align:right">0.07572 (646)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(237,240,244);color:#000000;text-align:right">0.07204 (225)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.1.attn.o_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(33,69,122);color:#ffffff;text-align:right">0.8975 (609)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(202,211,223);color:#000000;text-align:right">0.2146 (97)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(218,224,233);color:#000000;text-align:right">0.151 (251)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(222,227,235);color:#000000;text-align:right">0.1333 (355)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(224,229,236);color:#000000;text-align:right">0.1262 (646)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.1.mlp.c_fc</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(22,60,116);color:#ffffff;text-align:right">0.9418 (1609)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(216,222,232);color:#000000;text-align:right">0.1581 (583)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(217,223,232);color:#000000;text-align:right">0.1536 (1732)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(227,231,238);color:#000000;text-align:right">0.1136 (3019)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(232,236,241);color:#000000;text-align:right">0.09334 (2675)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.1.mlp.down_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(44,78,129);color:#ffffff;text-align:right">0.8545 (1732)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(228,233,239);color:#000000;text-align:right">0.1074 (2868)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(240,242,246);color:#000000;text-align:right">0.06121 (2584)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(243,245,248);color:#000000;text-align:right">0.0499 (1698)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(243,245,248);color:#000000;text-align:right">0.04807 (2200)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.2.attn.q_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(47,81,131);color:#ffffff;text-align:right">0.8401 (344)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(205,213,225);color:#000000;text-align:right">0.2043 (494)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(217,223,232);color:#000000;text-align:right">0.1531 (665)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(225,229,237);color:#000000;text-align:right">0.1234 (107)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(225,230,237);color:#000000;text-align:right">0.1215 (281)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.2.attn.k_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(12,51,109);color:#ffffff;text-align:right">0.9855 (600)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(210,217,228);color:#000000;text-align:right">0.1819 (339)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(217,223,232);color:#000000;text-align:right">0.1534 (280)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(232,236,241);color:#000000;text-align:right">0.0915 (153)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(236,239,243);color:#000000;text-align:right">0.07858 (589)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.2.attn.v_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(226,230,237);color:#000000;text-align:right">0.119 (119)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(231,235,241);color:#000000;text-align:right">0.09728 (595)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(237,240,244);color:#000000;text-align:right">0.07419 (222)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(237,240,244);color:#000000;text-align:right">0.07222 (682)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(238,240,245);color:#000000;text-align:right">0.07043 (370)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.2.attn.o_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(183,195,212);color:#000000;text-align:right">0.2904 (595)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(197,206,220);color:#000000;text-align:right">0.2352 (682)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(212,219,229);color:#000000;text-align:right">0.1749 (367)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(213,220,230);color:#000000;text-align:right">0.1688 (350)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(216,222,232);color:#000000;text-align:right">0.1575 (625)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.2.mlp.c_fc</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(15,54,111);color:#ffffff;text-align:right">0.9707 (1249)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(120,142,174);color:#000000;text-align:right">0.5478 (1035)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(192,203,218);color:#000000;text-align:right">0.2531 (214)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(231,235,240);color:#000000;text-align:right">0.09826 (133)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(235,238,243);color:#000000;text-align:right">0.08063 (2302)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.2.mlp.down_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(82,110,151);color:#ffffff;text-align:right">0.702 (2095)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(130,150,180);color:#000000;text-align:right">0.5075 (1035)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(227,232,238);color:#000000;text-align:right">0.1131 (133)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(236,239,244);color:#000000;text-align:right">0.07607 (2128)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(240,242,246);color:#000000;text-align:right">0.06147 (16)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.3.attn.q_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(36,71,123);color:#ffffff;text-align:right">0.8885 (89)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(179,191,209);color:#000000;text-align:right">0.3082 (665)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(227,232,238);color:#000000;text-align:right">0.1116 (637)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(232,235,241);color:#000000;text-align:right">0.09425 (462)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(235,238,243);color:#000000;text-align:right">0.08219 (342)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.3.attn.k_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(10,50,108);color:#ffffff;text-align:right">0.9909 (600)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(198,208,221);color:#000000;text-align:right">0.2289 (408)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(225,230,237);color:#000000;text-align:right">0.1214 (345)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(230,234,240);color:#000000;text-align:right">0.1026 (89)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(243,245,248);color:#000000;text-align:right">0.04834 (341)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.3.attn.v_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(220,225,234);color:#000000;text-align:right">0.1431 (226)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(232,236,241);color:#000000;text-align:right">0.09312 (557)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(233,236,242);color:#000000;text-align:right">0.0899 (564)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(233,237,242);color:#000000;text-align:right">0.08822 (530)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(235,238,243);color:#000000;text-align:right">0.08244 (513)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.3.attn.o_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(189,200,216);color:#000000;text-align:right">0.2663 (333)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(206,214,226);color:#000000;text-align:right">0.1976 (226)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(212,219,229);color:#000000;text-align:right">0.1745 (557)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(219,225,234);color:#000000;text-align:right">0.145 (564)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(224,229,236);color:#000000;text-align:right">0.1274 (513)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.3.mlp.c_fc</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(47,80,130);color:#ffffff;text-align:right">0.8434 (992)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(84,112,153);color:#ffffff;text-align:right">0.6917 (880)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(113,136,170);color:#ffffff;text-align:right">0.5745 (356)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(176,189,208);color:#000000;text-align:right">0.319 (2599)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(204,213,225);color:#000000;text-align:right">0.2045 (346)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.3.mlp.down_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(15,54,111);color:#ffffff;text-align:right">0.971 (880)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(77,106,149);color:#ffffff;text-align:right">0.7186 (992)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(161,176,199);color:#000000;text-align:right">0.3799 (2877)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(174,187,206);color:#000000;text-align:right">0.3288 (1135)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(193,203,218);color:#000000;text-align:right">0.2526 (2229)</td></tr></table>

## Activation histograms of the top-2 components

Per matrix, the input-activation distribution a = x·V_c of the top-2 mean-CI components over the same 2.05M tokens (majority-positive sign gauge; ‖U_c‖ not folded in — same activation as the act-signs / activation-examples pipelines). Log-y counts; orange overlay = the tokens where the component fires (CI > 0.1). Computed by `hide/act_hist_modal.py` (Modal, fitted RoPE), plotted by `hide/act_hist_plot.py`.

### h.0.attn.q_proj

![h.0.attn.q_proj](act_hist/h.0.attn.q_proj.png)

### h.0.attn.k_proj

![h.0.attn.k_proj](act_hist/h.0.attn.k_proj.png)

### h.0.attn.v_proj

![h.0.attn.v_proj](act_hist/h.0.attn.v_proj.png)

### h.0.attn.o_proj

![h.0.attn.o_proj](act_hist/h.0.attn.o_proj.png)

### h.0.mlp.c_fc

![h.0.mlp.c_fc](act_hist/h.0.mlp.c_fc.png)

### h.0.mlp.down_proj

![h.0.mlp.down_proj](act_hist/h.0.mlp.down_proj.png)

### h.1.attn.q_proj

![h.1.attn.q_proj](act_hist/h.1.attn.q_proj.png)

### h.1.attn.k_proj

![h.1.attn.k_proj](act_hist/h.1.attn.k_proj.png)

### h.1.attn.v_proj

![h.1.attn.v_proj](act_hist/h.1.attn.v_proj.png)

### h.1.attn.o_proj

![h.1.attn.o_proj](act_hist/h.1.attn.o_proj.png)

### h.1.mlp.c_fc

![h.1.mlp.c_fc](act_hist/h.1.mlp.c_fc.png)

### h.1.mlp.down_proj

![h.1.mlp.down_proj](act_hist/h.1.mlp.down_proj.png)

### h.2.attn.q_proj

![h.2.attn.q_proj](act_hist/h.2.attn.q_proj.png)

### h.2.attn.k_proj

![h.2.attn.k_proj](act_hist/h.2.attn.k_proj.png)

### h.2.attn.v_proj

![h.2.attn.v_proj](act_hist/h.2.attn.v_proj.png)

### h.2.attn.o_proj

![h.2.attn.o_proj](act_hist/h.2.attn.o_proj.png)

### h.2.mlp.c_fc

![h.2.mlp.c_fc](act_hist/h.2.mlp.c_fc.png)

### h.2.mlp.down_proj

![h.2.mlp.down_proj](act_hist/h.2.mlp.down_proj.png)

### h.3.attn.q_proj

![h.3.attn.q_proj](act_hist/h.3.attn.q_proj.png)

### h.3.attn.k_proj

![h.3.attn.k_proj](act_hist/h.3.attn.k_proj.png)

### h.3.attn.v_proj

![h.3.attn.v_proj](act_hist/h.3.attn.v_proj.png)

### h.3.attn.o_proj

![h.3.attn.o_proj](act_hist/h.3.attn.o_proj.png)

### h.3.mlp.c_fc

![h.3.mlp.c_fc](act_hist/h.3.mlp.c_fc.png)

### h.3.mlp.down_proj

![h.3.mlp.down_proj](act_hist/h.3.mlp.down_proj.png)

