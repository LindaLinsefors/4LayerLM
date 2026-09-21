# Decomposition F: top-5 component mean CI per matrix

Decomposition **F** = `p-c45e0001` (corrected-RoPE re-decomposition of C's target `t-87f91319`). Mean CI = sample mean causal importance per component over the 4,000 cached Pile rows (2.05M tokens), from `coci-heatmaps/hide/cache/coci_F.npz`; forward uses the fitted spectrum = F's training-time RoPE (no broken-RoPE caveat).

Each row lists the five largest per-component mean CIs of that matrix (component ids in parentheses). Cell shading is linear in mean CI, white at 0 → dark blue at 1.

<table style="border-collapse:collapse;font-size:90%"><tr><th style="padding:3px 8px;border:1px solid #999;background:#ddd;color:#000">Matrix</th><th style="padding:3px 8px;border:1px solid #999;background:#ddd;color:#000">1st</th><th style="padding:3px 8px;border:1px solid #999;background:#ddd;color:#000">2nd</th><th style="padding:3px 8px;border:1px solid #999;background:#ddd;color:#000">3rd</th><th style="padding:3px 8px;border:1px solid #999;background:#ddd;color:#000">4th</th><th style="padding:3px 8px;border:1px solid #999;background:#ddd;color:#000">5th</th></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.0.attn.q_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(10,50,108);color:#ffffff;text-align:right">0.9923 (282)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(238,241,245);color:#000000;text-align:right">0.06979 (26)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(238,241,245);color:#000000;text-align:right">0.06773 (664)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(245,247,249);color:#000000;text-align:right">0.03858 (321)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(246,247,249);color:#000000;text-align:right">0.03763 (448)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.0.attn.k_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(8,48,107);color:#ffffff;text-align:right">0.9985 (346)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(225,230,237);color:#000000;text-align:right">0.1209 (152)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(243,245,248);color:#000000;text-align:right">0.04797 (256)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(245,246,249);color:#000000;text-align:right">0.0418 (513)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(247,248,250);color:#000000;text-align:right">0.03269 (641)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.0.attn.v_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(223,228,236);color:#000000;text-align:right">0.1283 (159)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(229,234,240);color:#000000;text-align:right">0.1035 (241)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(235,238,243);color:#000000;text-align:right">0.08057 (174)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(236,239,244);color:#000000;text-align:right">0.07711 (176)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(236,239,244);color:#000000;text-align:right">0.07512 (301)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.0.attn.o_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(28,65,119);color:#ffffff;text-align:right">0.9196 (159)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(217,223,232);color:#000000;text-align:right">0.153 (241)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(225,230,237);color:#000000;text-align:right">0.12 (174)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(228,233,239);color:#000000;text-align:right">0.1081 (176)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(230,234,240);color:#000000;text-align:right">0.103 (254)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.0.mlp.c_fc</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(10,50,108);color:#ffffff;text-align:right">0.992 (2110)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(154,170,195);color:#000000;text-align:right">0.4085 (1271)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(225,230,237);color:#000000;text-align:right">0.1223 (2179)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(228,232,239);color:#000000;text-align:right">0.1093 (998)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(230,234,240);color:#000000;text-align:right">0.1032 (1150)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.0.mlp.down_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(9,49,108);color:#ffffff;text-align:right">0.9948 (440)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(227,232,238);color:#000000;text-align:right">0.1127 (2179)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(228,233,239);color:#000000;text-align:right">0.108 (998)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(230,234,240);color:#000000;text-align:right">0.09935 (573)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(237,240,244);color:#000000;text-align:right">0.07406 (128)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.1.attn.q_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(21,59,115);color:#ffffff;text-align:right">0.9464 (88)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(214,220,230);color:#000000;text-align:right">0.1676 (215)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(244,246,249);color:#000000;text-align:right">0.04282 (271)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(251,252,253);color:#000000;text-align:right">0.01654 (372)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(252,253,253);color:#000000;text-align:right">0.0109 (275)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.1.attn.k_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(10,49,108);color:#ffffff;text-align:right">0.9938 (730)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(223,228,236);color:#000000;text-align:right">0.1312 (215)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(240,242,246);color:#000000;text-align:right">0.06142 (280)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(241,243,247);color:#000000;text-align:right">0.05591 (64)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(250,251,252);color:#000000;text-align:right">0.02108 (271)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.1.attn.v_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(190,200,216);color:#000000;text-align:right">0.2645 (634)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(233,237,242);color:#000000;text-align:right">0.0889 (24)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(234,238,243);color:#000000;text-align:right">0.084 (10)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(234,238,243);color:#000000;text-align:right">0.08329 (102)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(237,240,244);color:#000000;text-align:right">0.07347 (4)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.1.attn.o_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(35,70,123);color:#ffffff;text-align:right">0.8918 (634)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(218,224,233);color:#000000;text-align:right">0.1509 (225)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(224,229,237);color:#000000;text-align:right">0.1244 (10)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(225,230,237);color:#000000;text-align:right">0.1226 (552)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(232,236,241);color:#000000;text-align:right">0.09294 (24)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.1.mlp.c_fc</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(34,70,123);color:#ffffff;text-align:right">0.8946 (1235)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(233,236,242);color:#000000;text-align:right">0.09038 (2728)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(234,237,242);color:#000000;text-align:right">0.0862 (1868)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(236,239,244);color:#000000;text-align:right">0.07671 (2926)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(237,240,244);color:#000000;text-align:right">0.07118 (1223)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.1.mlp.down_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(83,111,152);color:#ffffff;text-align:right">0.6954 (2795)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(233,236,242);color:#000000;text-align:right">0.08986 (358)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(240,243,246);color:#000000;text-align:right">0.05941 (1488)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(243,245,248);color:#000000;text-align:right">0.04984 (537)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(245,247,249);color:#000000;text-align:right">0.04066 (1868)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.2.attn.q_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(43,78,128);color:#ffffff;text-align:right">0.8572 (408)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(212,219,230);color:#000000;text-align:right">0.1722 (463)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(231,235,240);color:#000000;text-align:right">0.09816 (619)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(237,240,244);color:#000000;text-align:right">0.07482 (26)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(241,243,246);color:#000000;text-align:right">0.05846 (206)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.2.attn.k_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(11,51,109);color:#ffffff;text-align:right">0.9861 (472)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(215,222,231);color:#000000;text-align:right">0.1604 (728)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(226,231,238);color:#000000;text-align:right">0.1159 (24)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(239,242,246);color:#000000;text-align:right">0.06286 (139)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(241,243,247);color:#000000;text-align:right">0.05692 (463)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.2.attn.v_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(146,163,189);color:#000000;text-align:right">0.4427 (468)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(239,241,245);color:#000000;text-align:right">0.06643 (668)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(240,243,246);color:#000000;text-align:right">0.05871 (123)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(244,246,248);color:#000000;text-align:right">0.04464 (743)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(245,247,249);color:#000000;text-align:right">0.03929 (64)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.2.attn.o_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(33,69,122);color:#ffffff;text-align:right">0.897 (79)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(215,221,231);color:#000000;text-align:right">0.1634 (123)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(229,233,239);color:#000000;text-align:right">0.1055 (743)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(231,235,241);color:#000000;text-align:right">0.0976 (668)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(231,235,241);color:#000000;text-align:right">0.09732 (7)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.2.mlp.c_fc</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(49,82,132);color:#ffffff;text-align:right">0.8339 (2844)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(211,218,229);color:#000000;text-align:right">0.1767 (1977)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(214,220,230);color:#000000;text-align:right">0.1677 (1234)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(220,225,234);color:#000000;text-align:right">0.1435 (2094)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(229,233,239);color:#000000;text-align:right">0.1051 (661)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.2.mlp.down_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(71,101,145);color:#ffffff;text-align:right">0.7438 (1977)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(95,121,159);color:#ffffff;text-align:right">0.6458 (1679)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(229,234,240);color:#000000;text-align:right">0.1034 (2844)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(235,238,243);color:#000000;text-align:right">0.08216 (781)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(236,239,244);color:#000000;text-align:right">0.07766 (2167)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.3.attn.q_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(44,78,129);color:#ffffff;text-align:right">0.8534 (666)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(187,198,214);color:#000000;text-align:right">0.2763 (90)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(210,217,228);color:#000000;text-align:right">0.1831 (282)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(223,229,236);color:#000000;text-align:right">0.1277 (83)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(231,235,241);color:#000000;text-align:right">0.09774 (154)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.3.attn.k_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(12,51,109);color:#ffffff;text-align:right">0.9847 (26)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(192,202,217);color:#000000;text-align:right">0.2545 (346)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(203,211,224);color:#000000;text-align:right">0.2124 (730)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(226,231,238);color:#000000;text-align:right">0.1181 (282)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(235,239,243);color:#000000;text-align:right">0.07925 (411)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.3.attn.v_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(235,238,243);color:#000000;text-align:right">0.08097 (720)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(239,241,245);color:#000000;text-align:right">0.0654 (56)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(240,242,246);color:#000000;text-align:right">0.06124 (52)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(240,243,246);color:#000000;text-align:right">0.05978 (543)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(241,243,246);color:#000000;text-align:right">0.05811 (371)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.3.attn.o_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(209,217,228);color:#000000;text-align:right">0.1843 (137)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(213,220,230);color:#000000;text-align:right">0.1707 (720)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(218,224,233);color:#000000;text-align:right">0.1489 (371)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(221,226,234);color:#000000;text-align:right">0.1386 (330)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(222,228,236);color:#000000;text-align:right">0.1316 (574)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.3.mlp.c_fc</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(15,54,111);color:#ffffff;text-align:right">0.9714 (2867)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(174,187,206);color:#000000;text-align:right">0.3278 (2319)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(206,214,225);color:#000000;text-align:right">0.2003 (1512)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(206,214,226);color:#000000;text-align:right">0.1992 (2971)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(208,216,227);color:#000000;text-align:right">0.1907 (871)</td></tr><tr><td style="padding:3px 8px;border:1px solid #999;background:#f5f5f5;color:#000;font-family:monospace">h.3.mlp.down_proj</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(14,53,111);color:#ffffff;text-align:right">0.9738 (2867)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(44,78,129);color:#ffffff;text-align:right">0.8535 (1839)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(145,163,189);color:#000000;text-align:right">0.4444 (388)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(174,187,207);color:#000000;text-align:right">0.3265 (2971)</td><td style="padding:3px 8px;border:1px solid #999;background:rgb(200,209,222);color:#000000;text-align:right">0.2246 (1248)</td></tr></table>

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

