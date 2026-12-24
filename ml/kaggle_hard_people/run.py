"""Kaggle CPU job (free, ~2 h; written by ml/kaggle_hard_people/make.py, do not edit run.py): people pictures that the teachers get wrong, out of the Open Images photos that are
already packed for the long training (ml/kaggle_long_pack), so nothing is downloaded but the annotations. The teachers' own needless covers on phone regions are mostly men in
swimwear or shirtless and crowded beaches with tiny people (RESULTS.md, 24 Dec 2026); of their ~74,000 training rows only ~1,350 are bare-chested men without a woman.

  men    a Man box of at least 1/6 of the height, and no woman or girl in any box or label: not covered at any level unless nude. The boxes miss some women, so whatever the teacher would cover is looked at
  tiny   beaches, pools, crowds where every person box is under 1/6 of the height: the guide's size bar says that skin does not count there (Haiku looks at them)
  women  women that the merged teacher is unsure about, strong .15-.85 (Haiku looks at them)
  empty  beaches, pools and coasts without any person box or label: all answers are no
  heads  only the head of a woman in an exposed photo (a cut card at the edge of the screen, a round profile picture): cut at the chin by the head's box, so nothing below the neck is seen
  arms   close-ups of an arm, a hand or a foot, cut by their boxes (two of the user's reports are such pictures)

The phone model f30b picks candidates (fast), the merged teacher (mean of the weights of ft8, ft10, ft12) scores them, and the wrong ones come first.
Output: hard_rows.json (every scored candidate: id, group, where its bytes are, the cut box, boxes, both models' scores) and hard_look.tar (the pictures that somebody should look at).
The first run (24 Dec 2026) read the packs over Kaggle's network drive, picture by picture: 6 a second. They are copied to the local disk first now (25 GB in ~2 minutes).
"""
import base64
import csv
import glob
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

CODE = 'P)h>@6aWAK2mpD7m|X=jg}rV>008XN000mG004AyVQFq(b98lNWo~pXaCz;0dw1K$lIQ>W6d2~*djW@pNJ@4b=F+o{qa>c|INsPvc1NRwfFvj)A^`*dMadrD&#>>u**$x9_w3o%7xLHH`c-u|8V^!R?#zEHA4??AkLvE~dUaKGuh)B%hjHSRtH{Y#X%ab`bP=s5&Nt~SUPmvZ@`n>AES;0_FuUnHC{V<gn>1cH>9)+arISUuvk1$uh)Vy>)9=1Id-K|HA34iB-8k2$o_}=oA}tCoR)+ayR8E{#m@k}lIE&WKZWSfYRg&%!$1U@1QAP{rt7sD^u@or!&T6{}6DLcHxQwr(!XqdM+I$xm5x_or9bdk9{>mw%a88f^P&h@pELHRFW__$)_}Q(qj7w+m#G!`-{4vS}(u@CdktS;oBVDIE0(BR~m#fl0dX-06p3bA9h?7fa6PDCe!Lt=+*~GbuqRa`4ESi^nCkq!&j%vrVv@B`(ySQ9AvvoMX>O0?k^|>?j{ZZd}z6mceu}+fan<ICbt`{`uI4M(ZH@eBv9MixH;rY&&;Z-y!=6Mt)#VReGaC^Clk}@pgG;!hrfUILG&%K2-#+ztyL_p6%TEV!yrB-QJi<IC_sQMzxqJ&mY)|`jmrzzua+@&)Q6BJxWVV*d>@1Hx<CsM9Qi|No0&7XfACD+HV=Xso!#c_6967Jx632X|Aa=Rc9G3A3nn9o;Eu?g2}`VwX7d{sD)=_4(HSqUj0aH*qSuXhx0FbfVLOcv%vq`%M8^_u3IMqX5pvRnN*PW30Or~aIpvcGJjt!XO{lSR7G--=sPs$At!xS;hm58_R9q`xHF4Gk-#$;{0Al!jRQ;wK3gNt#dn<u+mX!!-(gdBpqV)$<pQD#+NOkmQRz+^LUW#_KZ5^_Mg$kB$gpKMTv1A16hWm+p`@hI+Dy^Ca9vuKpg*3jB40U`d-g2t3b|j@8E1o$LKekbVC2^;w|4_np7}_NDbLpe3edA(UT6(IP0LqI8^(2)lj>C(haFaD4QU^X>O<UVZ=O_4F-~jKXm*xA7t(deB#d;gL6Sgxcg4MFEYNrHfk!m7H){f@Tm}J|bMaCd3qqQ+%fPA9b^cau5Y6P)Or=%ia3Ux9f#NJ9d7RrL@5c*{}3I&Yg$Hk932MyH3MJkkCY6<z;{G;zhY4@}=iwTALE*W5=~8#fg`gecBXpo+dt#Ik%^#pyxT$sncVKdJaJuIp-H@{%NxhgXo%&K_mQj-k8dx*U$g<jCv>d-DVGX)$2PwqRu_fLq&S+;OWFctJ|=oi30H+@Wv!6fk6^E2oolv)GBCr5x<R&zBv1Vy6Mfgi?D~`2+HEC9~VJ*9mYfi){*PU7<%(;+dKN^?CDFYC1p#ZP-*U-5B<}}5Bo&!P9HwvKf^~Co_`%jJNKmT5D6T4N3Y*}(NS+a{uC9)<5T(buvM?jZzoKIzWny(8*0I92%p$TRNiKh+j}-S{xPP_y(^CKrZ^7sI9&T>xunS&kG-SlW*%jw^X==iJWumI?J-U)qGh;Um#%m8_1Wi`o)7=x!@vCSuRi?i5C7)Fzy0v<KK%O+|KY=b{P3SX{O1q<<->pd@ZUcC_YeQ$!~gv7zdro$5C7-G|8;stM}(s<&fdH^`|k5^|Jk%C^QZ(hoQG>dTEf}<mR6p61O<)>6W1xRnF4!-D0_4h&dc?!^ApzRC&%4pPD;#{m?bg6b$k_B8^QgCXm?TG`n1E>Z)lej=lDW^cY4H`dbHiBsbZDK$yG5StYBgb6p;SWJ0S-CfE%MrM+pYZ!oU`;!@@r@!=dSDBBXf-tVFLK&%m>%FMoLYI(Yr{(^qHH7mmxUsx>VhpxR;VDP#rW7bKAoSEQLJh;m1734OOo8L!(jMSyQoqCzj2Ru^1=m?h{smH5mVVFMA?uXo`sQ3;wNwaHiMI+9J$2i1c-@sSoKsELSPmcH}U89kbOs=*=BPV}ZE>NHDl92$4wj2;i2bcv1T<b-zA7O~jn$&hAwP84n-!^)#ea4u&V()iL8qK4y+PidXz&UiR}MAU|-h=5%Z_O<uBJ&%~-Pd}w?Pcuwd3faabZn5g~(s_c^#7chz9b<S_EYkqaPz^;10cvHzcTtJ<eznGbML4h4rzdUVXGtKEkmip3q4eh*lW=sy01!mF7**Sn41qVad-HUgEZm**z*%~Pz_q6<d8+&0IZvj}YSL^7JvA!o&Iy<u{iWga?0BlJE(okDEBd>us>oQ>gqkIG<BhzSz9bs1W|kY7${#{kCelQI!9ReFbD%G9k!7opztdi$nI?V|CbZ$|k`n66;5R_kjSsQL_1fz(wbp}ImC7;@v`|2S2kLtb4eW;V2rt}@vP!z}KY#w>`OCAX->Kd=en}$uEFt>ux>j*{Ex4lzr=Jk5?vboZ*txGPi6kWE^Q1y%8P-=y%4nP>(Kis$m&@nLWrf(U(2Q1Gcwd&7X^12PCXUOTWT1&NBLT8cd-{e%T4I6NoYy4wfRL6XBD{cPJ0Nz!axvCI?*kyS%o$?^9?dT4fjfRkaO+<l)`tM|MV=(~_(x)0kAz9OqsPRx_`i&D$qk%PRr$}gXP4*03+IV58b4Om#(1lLNzF3N`Xn8dN)*6`L9g2+UXmW+4*ems-0?%8@u3nYYQmXzN@KfbQIs1#*2~tpx;qkq##9f@V4^+-g!G$0BmicYs;<4-Qk06Rh8MbF2)aIgxpRdKpf9v%A8~Q#_}Dp7Rs3kZj<X_i-N)wL*cmt^8$VVM<<^Ujot&Tn!Jn4fjHDO6QaLsut>h!mp&>f~$htf`(X<24Z>#4rJPeeenlnzEk1nX|5tiw(wbd3ru+4Sx;+DGa_57bn{^Y*rt2CZRE=d!uj_aV&@J@$JlNkEtC4C^VWC}T@zGG;!ym<Q0N!kp)dHUU-&c1`J>h@Th4~pBQT!B>(KtV#Zrh2lAW&sl+{hA*1G&doMZynx}d>jxzb8|Jgj9Six6+xds#hynLB_jcW<gUN_J3Kk=)xZmrTX%y&W;|a0SO?d$cl$ODw5q>v%ZH${YkSv!|J>T~B+f6w{7Ud!Hvc@%=i4=HdA0LDW^w=-DuG;+FVv0@Em+ZH`kQ7X43UsFxQvo057+TqSONZk?$Y!MpGh?y{z23Zo>)>ME*<y!6Cp#zn${W`xp#=DK<mcD)|UUo(0+M6b%ql#nEKGDD^mU9xt@;WYkHG98DUHa))g%(W=!SPt{Oe+cW--tBoyMIXEE`^+n-tm&!;ENo#pkN`#iFHvWW#ZJZuXSbDI#K(k{`z4ijQ%6!QNsCB)W}jCe^1Px9O2Ijk&gL=!s{{ZDshB*oj-a)0^=JYralw)mySuHE7-vC_BJbZo-ns=hKWnCVJ6Or0s(ps}dwRdf`@9(6#;^j}SN#t$D>&A`4zV?MnDGpGeY4Jyy=nQ!#zWNa}9d(Deqs4CZ>Uo0IGko!h3_Y{S#x{&5ie=D^m%ovRiQri{^epHc<iDN`0$kbv4Tt~|i41**>$Q?{_gp==D%Rd?e!-ksGuhd5UbSN9O#7<pRGWJOC8YxMGEmzQNO??8Ujy@&TDz#`n2LL5@a07}{Kyf-e#P;Xh5Y}{Ptt5}w8kO084{K5Y1ICRIl9fB=oxE$gI`25}%#q&q<qZ&S+$h43kB4`N5Do4Pn#YsW#i+}hzkpHm&b=?A2A@*~T+QD46|<dw8PWi;=F60o4PsHmXbM~LAV$K^K)#Aqm`BPUE)1aXCSvd9SJ3sq(OAVVhziY9@W)VTqDB>jRiCA7Hkga#fKL1jvjQyx<|6Pr)^^ckx?VV!d339IuB|+_k)W-Gkl>LN#ONbeQ0&VW&tC;E&c1vTeE0mTuiqF-i<y9e4}&x&!D@-#ocHGIC`@`6+$gprK&wsyU^<c`h9q_7c?uC^O_Z4U=3uZPw#=<zq||`Ss?`?{yfGLqL`*`%hwt|2*oaq6pm}4=R<((+W*WaLjF4_d7ZvGICaW|4gS8{2E1Fcc!p~ov4TmF#jjHKlp{zQaZBg=gVDb+|=fpD7!f!}0b5`j#FKTdQIS5X#f{etncpWV!wE2y?h(i%K^3EqjvMvbS*V|$>eUon^uX}m=`YSC#7A>j==s>Mr-$4WNyRnjmSW)=Vk_J$$qJ=_XMTwtY!+y-o^YCEP<P(QtJNr4B!=^<7XdVq{0|4t53hQOt5jx-yCfEI`qbFw<QKv+5Sq5|ngal=1HVV(z2!P2o`&VxjL8%V(!Cv6OQ6nO<0%kL59l{}g3Po8fISn+&w>Uhg@_c1!bH!dIP*tt!g7&o-5@_=rbavE|*;aV9;#aM0jnTL+TI@SFR0MF{;;(HLI=HPZ+|kHFO#>;qigfIL-sZDtsS$?PazJZeMENz4V-a2E;ewCPXyNsegH-gnaxq{_DP%lv|0)}5Q3rq9V1o9bw~PSehaH5V%g|A6{k5rl^2xr+U3$}Af_x&XM7m4Z5<S>v{P!+AT(<D=1nR;kZ9LFo2jrE<m9k;%evd2cq-UOIDp&@@F2GM2@V|L=_En|UpvTnz{I-mW=ik~hPSA%m8zgY_P=g5AFWV3&qSJ<|MIy)JhhAe8!k5yFR%GV+^E82`C1TKi_(p9`x8##M*E+@XzY4cS5r@g=>uv7VC-fn9=fj5eGTtc3VG%`H@HVCHTB`9E^lE@tvH{%j?*`+CzjH_k2>Wtw4cxy9FE7_oK!WMte*5h=!7I-p?RmbXt+FHy{&+=WIfh6iPatf~LHmkB>MOdSM<SxOOip8El#-%+Qr=C?9$B)fR#MrjE2!dfHxE=3p7Y=Vh^d~a`KnQCW!F01Q|qQh_LQC2qJC1cO(0cCix_Hi={+goKct}4#FH`&)R|hmQ7Cd_PTOFt2>2A+O)@_$!aNUe8KD+9KAX}*K7Alnjb;uSpr1wgW=rz>m{rA5t<#&T&+X%?KlQe=%XWubS}c;G+Z`Pp{mpZjz9H=@a#Q^pp75FHjCF$~Dq!g$$vY=qgS5hs0AMN)7m{eg%-~tNPV>KsVc3TZBnNQ$Hi7A98Rlvz!6g8^sgH!ZAAkBOVc^aAggU>VwWI}m{E2=tk|(3lseUrP@bCu=;zGAfkN_zb)y93jikBq=NACcX_7u@l`}ybnlm6HJA1|EQE$KV-b%cKx4!{BjTjlBYa^-ye`UgJ4diDH8Wp3I~XE9CQjn4>MX?B|%!d!ZaLmbb?S#czSVBU8~00mW51MTba_4Tl%k-5PrlCbm0owJduub$zwJAi~k`WP*Xbi8U*iB%QXy(DO6z_<C_bAIPM>bJ{{U=)I-SBgOggw=_jT$(4R9zH%Yosnv{7s9tuo+=Pwzgl@ze<4E#2oREJC8aIs2X6ha`XP?KPVkFL(%dYfYtk2|H@<vO=hg(YKDvf2z~BQ9vUWmsW8Q(JR9_w_aN!fR*>2pczH>??u81eC!%gPueFF5F1HA(hVSr;xQVjD2oJQD|Vi4}eVAyBG(FvVSAwb==iNGKTkU~xp2~!K;?Pp?!Vw_|YrDf8mimZ<sM1<_HlsQ=wOTD2PKh<aY{GL>7;#;I+Gtd?xT;e&~KWm~72-*$g2VSzt=%Ow!Nu5!>4rr>YcQ@4)OISg(3W{?=Fu_4&5pP79VS`I?wZDK`0$Q4>B@AomHgFQbHrsd_&e3Gt3Fo*DCv1}%%vQ6Py4g$9?09lwH(NyQsnV2(%b!e6E!C1|vW87Ic~{e<Fzhnh20t_XL}NQ*vzJ7DvSRv3VO!HyVNqQ7fzWcXr-Tj@{py&Nl(HG*6nGi(0lsV`sOn2X#sPelJl}bqh`SVgsz}LNh3lm@bL`UmD$2!j#7D2dRlGQL{=|Zh^X%34O08qRhO{gR8Ke1CjTyk@PT@Kg%(RPyxE%?<ma*!7m!w5=uOuzzO0kH=<&kFx<rFb@f09}H3EKgldQjL4ajZ1uX_UK_m<LEaQ=S-X^KW`%7|*>dT)<<^DM~mva1pchq(^vb$OoGIbD=313|Ovv>iK25j*HT58M|bCJ;5*e0%Hm7VQH=srEWxSaFy5~5?>{Egwo!PU#!9`Iv<QWh^Fu?v22s@c5^O9F!?>XAR%eTG<2w+DPsD2rz&hHr!G9I7p|DHhF1=MvM_0SBniIm0draL1k9sN)|%yM4~^NZ4$U0>eBAJS8Yw=aehoW0N?Wd)6ZGd5(I-itl%3SD+x8D{JT5h-f>`9YaYjorUu}~sz0^b`nh%%^HlC^FztGHQMia0ARlvy_C<B`yD@wo?w}}(ZphEw|FMrZIh&Mj=3^&5=u!Pbv&hEq$7qZrX=Z1ZU_?Rx-0Pph>RvGMcRZ=-EsZ%^<1uO_d*;|5N3W+dgLN+7lVkJo#DRsfP(O2FY0uW9)X>Y!gJ`18f*Eo$V;!TV*AI9ryN3uEAS;rCR8TxXx%bmj=NPi&&5V0mbmC>_Z1jGpLM+EMU)?T-oN6Ko#+8hywO|(gKA`rgwT_o}#`|)B2>8VvSO4F6CqvA911GB7a?35zMRP=OX$Og~9wR<lKQ%Q|qDe?DM?=DEWg8OphPPl#{jDA2nZ>+SPzVkCE8rnQ>Y#M&(K?7o>xbWWy8DR1_wWT$)$3$_EH?uTd8<h$LV#~rWIDugh0*T0OBq|1g*t*maVWe+cwXj>Rv0j4JUY)DDYuZWc8FokC0qIbE5hZo6^`0f^yYc<!+V@(Ep~&6W=NsDn*XPMa?QQiK^p|yENCG1wEb9=IWd?BY*F2u#aabK0Vn)y73qCW#$DeDqH7$v<1NqSr2?RyqJjMA{bpW47wBwWqd;*u6nR1EeZMjUuJ8nko=aQYRlrwdmi8D5f6d^2HAtDs9-6~#3wPScTT8jljj(ng;1tblZLEskAn&jLVuE?b4CDRjYk?_v{r7wSRm`{Uc4{-mV;<pPgO5^M8pIzfj#yhGGhp3-yTe{bcbr%R>5i||MLAHpf_M}C3TZVuAqg~n<NS{0Ev)F=jpi!HEs{;TTz?a+gy1Uto7Og%8NJUM^I-vr(&#-`T+1)nnulo$SKEiG&X}C)m*4pF5D;6PZZ`9~N4~yuoBM{OM!x$$1@Dh<NiXE7vk9BGp-0e=S9(j~}wp!uG8~)@<49gUgN@OS`@|!eHK2&9zCE^nrp%l^*#w(<?=B>3Df?=fWPNo_^;B!MHa<9o;El*s~Rw=_|&SuZrZ0%Vno-1e8dUqQ~>xK1v87JX--2k-021W&K36kv`$W#^D#7@{vL{G$n+dc;Y^_^`I1*I(`7%DNT@hEo_-p-hl62FZ|L0vdsz53phgCQYD!cSe+Dj=N*2WLf>gxWPJ0K&$(OA_W)w2?mRi4)<%uOU|CTUr3|2e!`yX2deU$CquCsu(bhE!*bQ2cW(EgVtjVUxjSTFgU*>Zu!I<l5cVHOJ(Wx6?nvL#WVCr&E>9qcvV>|ib^--IoG=>b;S#Ol}S(1B$%z!Ih>Xn_<GH<_H|u&M=!*rz-FPJ3d0nIjnCk(J=$k5rBZP{07hMw&O~C^WPZ3U(>blED`5qFCrS`Qu$TfW_AN#fK?5~2!}L{Ph{hly#Tv>A{M!Hq<y+EUX;Zkh=jSw~;BXn{fjYEaHVjcNhon7`5&gaMXR2tl1jbfsttNldBUcvj2^;K951Ma&@mlEy+cI7kJ}}z<LZWTda69;z_>MDP^&J@VgKR2JS<z;u90CXt<0R6a0`e_j9M#XTh4g0@Z3Ei5`hoZpkb==<l+w2lF9Co*3l!>01n&+0B>loF-UgYW)u5S9KB~c5-`#2t@*b0Iyj!J&WzW8S`R4598zY3fI5*`D+2^wm?ofFskg!}B*<L!dj{<Q>rkos(zklAZ4!`<*oJ5k>dMnb12qqI}S$;yYP*G5`e;(h6Os|6w#l}S-TD{4+B0;GLQ5AX^gxkx2!;s)m;XB`!`oyt{NW$qf4yU)ENxW(UIl@-~iuJ{^rxJ?2^|fA*Rw7vNSpt1hn)m1eyPLk(oE>;u59_soNqoR40bVugEX05Z@fjN)Y5FXg4#AD2+Z19vgk-18f<(6Kofs6Qo~qB>ohXb-ElQ$Dg=RGzJdEuome@HAiBU<>X?2jymX><g+L1>7!j;eVn#s1abv)OK9DCKUL1<elUvr$e#AR3-cLME1qy1BpD&_-*8O2d<(M&^Lpv8x*JGCPmiHwu9hm$56|8z9=^bz+O>rsb}L8j#t6WBzBb>xder1a9#No|3I8g9!Yio`)JGL)ev#t>I0NoG@t-*#nZTG12IHL4fzmR066|GU=lc;m=5KNk<<i_W9hItkZCl>EG8%oY#j(rcr)@?GY@-yV!GeWCb}eA#fIqWLcRdxhGX>Z#AkEGmFVqbk0c+6S15%vFKOeP@7zNfa|Fa1#Ur6$R0T?>WFpVuC^yF)dtG6}I|v%b+N8#6cnW7V%G*bXk0yDQWK+wo^RR(T<+810Je)z%tzdTAGH6#4!BL*&X@A!;?F-3s`g9Q52S({WFZ8){0bf44Th|0p@5G2EnCd>b!ezpBz-|tS(|GM~-RB&%IXaBj*dvWY~X5wi+)62vtr?av6djsCDA7I%Ya5ggRUhU%KKm4JV7zjJQps15$(uzn3v<x<kzfnOF>!9-x`d@s`B;yyR$o>5j<}Y&~F&gOTUg8efG4d!s|TlNFuHq1Nvm_m&S-;07d;Bmk^R4NWN=N)I3EQnlulSB&KnW628;rR1bY0ny<LWfkwxWk3(w?hdVT1{qo&LK-LPUP7%R;J^2nCK3t{%}=Y@+7=QSQ}?7*A4Nh)lUIk3{B%%v&caXoKnFjXcVSm`se%@Rd(u2R(?5!bOq(m&Q$C=)bB=rB{zP0{6Xks&ANyc*EnwoM?p9L`#9@$%VDZ6@300$#s{3sYNyJeO^#Hnk1?|ALlSeqtebk(L`^N&%4>LrIxoD+bfsyxsm#_R$Zoc@X#d7}Lxy_6?)?v2cn0Fx4HL3q;A}%9vttqras&xq04Q$sb9eg>eL&Y0v6)Wkr$ZH!agvCy4@sss2)uKl^a#B3ol~<8OvUeYTsqjF%H3M3mU)4fBsb!Am?~FaAmnt-t-(GnA_MxkIx6oj0x4f=%*2?v!HvaasDGkaH&YE`A;1aB9PFS{J-|IvL6ezJm+dyIwh(B{a9#hGm#0nvWeu8M=xXaN)Cky9S-UJ@eZ`6qcQeD^`q9Qdgt}%4GwVr1-Zx^z<iYli$qqx-9?wp>-COh~TfaeiY6XkAF(|~mH7lKmt**1u7va%8a<$T}-Q4pu<mo2G@wqm2KiY4fl<C=?Q^pbAMQ-Q)hP&U^wo{btVE6n!U_w>Jm;AoGd8_Q6}UG(cR8J5I@UkPu4S~F=LUk1NjjyoWJ;irSUxmJ%I47BYQgrZ)TFAko!Xkdj$>@qGmR4F;395%!y?QA4DNa6M$mR5AI&VO^5Q#awLZ*Pgc{Z)(GZa{G4rt~_n(XFTl3Upf7_8|z&s<oBILVxV+!I3%@YSNo$q<s=g=F=D1eRX?{qBuG~g`qr-D@j|#LSva+w2?&&1YT1LmT81Cf=Ps$Oe<+?DQ@MsdiKN97r~n^NmV*yrQcGKSbQ;t-AW5<^k!mMtdvn0&}U*^*5(2pP$<p3`u6qnH_v}KWAvI4)}g0ec-xn}9nK}NOO)(JXL`zz??D7etu%<3f49oe5bOVOcQ(~ONW9zhj}2JFeGl*ddkD0up=LXG5gt_gi>M3lO4oLoy$8*{b8p_YHQNF~!ys3mpeSCjx3Vk;ta|jI*IGL+)(m077qzJPI&}Uxm4bh)Y&_Ir*WqOlaUkJ-FJ4{w91UJ{xDa<7WD@WkaMhfW{$bn7e$1(ZDUyI~{k%uR`vDu?3$Tt=XQ=wB)uwT+DtL5s^vw^a!4IE&efAV7k>2$-*QZ5q;`BD0f-i~6>(c;6FiDRFeTzzLI!n+R$J<Tsy*Y+>N$8R!{x|7jyS99BJ|`J)2K<ot)X!8NDC2tUzI^uek6vF}ao?(BbBSbdsAm8?d^C^jZ`4izy+;l(!m><)EKSXk#4-v?EYp-Gnq)vl^QRIHR>qr6P==S&o=tp;ZAO}k=bO$N=2Xr(H|5UjFJ^k+4aHd)aRhhQsHIg)lLU721?@QQiO6ZShD~N#Wl}tKO!sU=y8eV%&x+k6HW7P;A=nI4BN1oD)~f)c*GNI}&5Ku_Sh=qs|DkB~hCGGq$axX7CJdW9O(1oHR*3+N#*c>s;%yNe93A)iG3<^=YPX2XTk&vYfWUm&qP>;Ki8>Fe^5WGEDo8p<b5za6Ii?4W@$Rzcztd~^Uh<2nZz`QwPt4mPEHS%POtV_yf_ANGA3j^_iS~SwHo`IrIFX?XaB3)3ee5HTU%-1LDu8&G>vR^b1uuII!aCPBZQYxX${JhRKq*wAefJs`{G^P-HFhD1RoCN%JMUAA$H(mdjD<}6uOY<l;$r2>cU@4I;)rj?HobRb(pt8kI8moPC#1{HJ8Hl^Yu<*K*SrH_K_ge1MY@|u-2i_<@&WB|#7M{kRdI|2aJ=~;Pk`GfvBOULz<$uOW2a2p6rpQ|x^?5+-Dt3%klqJ1yzU9cM!Nqz?wcPyv3E~VlkYXHK6-w5$VF2wFtgh=v-rV~q^fUbE4V(9nR3<ko2n9qq6I&k1g}vd_)+=3J^$wES7$HJ-i-bf{4ipJUA2h~%HD^k?*nKJasMDdFHoWrpz-|xYVv}O-?`N}ipFO=iI;JdpARp5TF?Ja7XE?Af?0+j%hR6)j7G;=a^OkOU-;~yJrBxydkMWZ4`$otk|c;8_%0Cwq_J!T?6i((8+D6vK~-PB`J$ty5r;_M!U3C-hHhZ#y^Krat0CebBaJ+=gq#~-3rBiz{{R&VhjO}Fv=j(K1e*$gB@!JVu&WlAQ?Lg>1GoE?#&-7x-juYr0yVz6k5LEx+S{Am<l(XLBG+~+>eNk{BKAz3bD2OD$HPAEA*{ga`$dytRy+2f&s|vgDy7R34VsGX65dMmiO?J94+(cLA}NQ&ob%5aQ@(!i<3+1U0a>3gxJ#=Mc=JlU(f~W(`jIA|U9?uT3KWobYYxtD^&;>Juc{YvIQmvHTwpzIYpM3idfQ5j<MOe_N-{B3m@Sp*ol#3(NjQGgrJMYT6ne4Gm`vFzCvo6B;WUKHsKZN`vsD+&GK%t+<jwKe^PM*<eKw0_<a6;neH$eXJ7*ekTuIRlA)N3=<5eFOk_DkB+o=$#1G9Bv<<7?Wz3#+zBZ+h88u@3Fd8B+uI1M2Q=aA;pCHGtpSZH*vO+&Q17V*54QR#8RAO)L|F8rA`f^yc6Jd`BqMRZU}OQQ0A$`uU!QCZuKyc5%$pEHe7hlTqTB5^o<eM_Wtb9NJ#Zf~HoGeF(QAjPOC2GWCZGDONQ3ozm!)@zaFCA-aJaFUENKK8R=^n7GOw#EPp7zY~a>V6g?hYgYTqUp|@(fePvF@cA0yhY#&jlLgK0TlSCT@&xePf&|K?WrVe9PHX2W4AuS6`;Yhha~N^&*7{8k{*l{IcFvsE|<oku+dwK@uE}EiiWJyH^5n(kEJYyVAz(z6541c<*IZW_R6ZY)5d;!66Fzgk_5<XvjvIylJ1uS5e678_G(E}8_$a-fkL|nc=O7R9H~56layD#i5!N70nirr+RwPXTHKlbDRpbIVy+e8bqDLJ%PRXkaCI1&4^vj<h}#r8tjYS)-xT2Ig|emr8{C!g!0kJw_W0&h+1g2WewA4s-Cq*o49YFUZMmpnFk_lz{JPi2m2Lke=#Voqu1c1jT18y)=xVv;s|aJ(i1gVv{GOCbME$Pg><3npp26AXvR`|K%-L(f3gJ#~)JU4lN#jkEdN!u-0R1$$O-M}Z-Gahx!zyOiN^5a@muX7#bzE>!p3XrA<R3j6jK`-vucNz4kXIX71L4o5lU2MRb`nT>r=$@D)7U57*iy+6x@|X$Z=!V|xdo;-p3i(O4`gvwA4O%)2Np5*;CwzK#GA9(aVkFIRq0|OR&ZASh+-BC6aG~!&U=8t7X`6*p<G^v7jQPW6%ET{vB{8@J&m2KuyEc{n}4v{{6p2|dyS|4Dp*N*X1%lfdhfV3l>KW@4F}2irv}~j18+)8QhLz0D1a>B>anXuKoQ06w5atBk&b-`O<U(F(NVY=iv?17zKYD};cEdx8?KErq3<9;OJ*g@Iu~$Fq$Zy*1w?bUxZ?uhT|rKbgzF3VR6iC;En1i?a&ouB31UWxxXUuHqX-9N^K_e(kXh9!8)kML6@`RC`p!>8(u$v)BCD=#Fiwxgg8J2~@8O{wBIi5Avaq;K=BqqS(rpz#{S^m>r}>qmPK`Ob6yaER2~G%6<+zRF{vs6Lu9AS87JNAbzU<7WMq7Ju^qpzpy%}_0@NP$sl!Zh+;U?d!NR+}7p?0lP#Pb;&XF2S#r`HjO4tg22^GDb|OEmGtc(}W`<J^Sl#7@f&1R>O2Byr!diUa3FiK;-tJx}JiA>2e9+G)`G1^mbot|d;r3Dwe3&azfK6Z`dZYu=$8ohQUM(Og#qjp5@ecf#NkWHO>(?Y<4P)@UuAQ<G2{HPR?uqf40`6G4s^X|AqoEz*OxUKbNCTsZ2P=;=boULi!q3bxW)IP{6=&hTqazl6z}w}YKCnvD9R$r%5A=SR6`sEWdJIL63pC^5K10x!$(N(E@?3n!4W!HO~_I5{$y{`y6>hDOk@Qfx_pFun5{`8>3jx-EKeK_H6`e3E8><mczISl3<^)?4cSCOz+>!e$-ETLHsv<vNsDZg4Rn`xi*jQbEZbayrQha1M*crcyyq_+y1zsFB!&`n)!*Uj*h~Br2YoykMGhj`q;IYxRZ9Fr>qtt5;WE#SaXU5F#o*3$<#hjKUUAu<pzeWLTv;7PvWSq!G^QJ{nxmy*`;Z4+&3CCrILR{pe%Jb5%Z~-@xwQT}^1YFacKz|49Hq`~hienwnlov}FMp+@3KS`aSQxMkIJJ*NYkLsVDP$C2iYxCM+G{$S0a7YwfmJ)CsgYaI}nT4wRPb$CJj19Ga_}#hi{Gs`&{QoxoA<dLYRxA&&fc>_7abI!9#HRZ{j`59IXM`SWA{^qYOqZTRdBl;#>*W3*NoKf333?}T~I6X#*1l55L}wa6%en2wArGwKk<%(R-9(z7z?>8dB~s+QD*lWqHOnSa}-%RPMbhxIOMXFit7+bvr`uFL78WzDPvEw!WcJxky(I)ZOjOdp*pJhDVGrgtEA=Q5DPDyBh6$(u5iL<Jm-gB}_ZLX~HQMlio}&$}E^?-O9-2|jS13Xb8qnq1*phvK5)DwGwK7j!9X@{6+{h%3_mC7vjbB1##7V^5NyC)(tsdeU@dg`x3T6`1zNx{%IcgPfXGuBOvoUgl)n1YW!hUm|vDyGbe;p`+LHtdB?Vx_5<adi`3LL_jNWJT9D&`hH>Trh?xp%mg#_b6?m-gzc20leUflGKG+NYRb(JS^6{0J5JUbs|c^yII$ubHZlZpwmI)~?W(PowMMt~stAs%72W46X2dpTm^GU)+JI*}sdncZ3<7Dh?QOwZFjG4ti|1DXd)B#ZBg$lZSh=ApE+Ywk-SM!x3~3_v*r(q=gC63Bp1$phgo_tr3DL%l76{GQrMM&V_l|@^AtF>+bi*4LWmGCjl<Mn3D1{6Gg`g8PsqT!_f-YY}#g}H_dV?ADAE*}Gxu@QUUjz)YVCp=r9Bl=^WgVPlF0zco1}x#_gX>~IebVs6pbJ$<&4N+Il=R&<DwH@*DxjSBGU3am6kJN#l3x3wUny2y%^Xh~676i`HNqsTxOJC%?{kTO*0^HYw6B2j<-~~@h2p&!|GpBe=Pr_R5RQXu*h#_ggP3#P2h=nn)rC<x=ACDl2u82jn)P0~?%YK>-@2>2m-9jOMcSt(s+2OBWiwHguLZ3!TfB`3lQ{j}97++UzbC{&r{&}4ybO53-((@`s*{yZ^qkMfUFFheX;)KDqL(}7jdaJ)wd1|zm|w5ib@bUF5l3ypa^0dREDYQ#a-vZ}ZGL>^WHfdIRVA}rdngL8#zqC6>BXScv<Zm_>++n9pXV9|oS7DS<TBxgO4r`;tW^XY`(3x82o!C(iayn|eRlL;wQO|au5Q(0+!H1R3Ey!mu^(<l9~D`N*2pWTRI2fb&=X|K!&R9Q0`AV@Bt-T)?wkZpPu)pV!nQLc3WGa3aeQJnHMPPbq1?cVizttUPzBOfa6RH%aeHc7ie~9O_Qzu?x?PurRau9H=<7(M8`9Hh=Y>R5L9-gqu^8=eWF<4bATZFfs1Gd4P&=?^&r<}lOncjMIe4tCpu(+HU9$}u4KzB$);jNzp3k|*Y1B0P7z@Mtf|rus$Mn_{D~TLBVxyb+Z+c1-99mjp*%ITO)~1se@)!}b)HtqbMV5SxPE#Z^esQk46{xJfye1P?XeBwn0;RdSN;pl^q733iG41u#x9LNZ58@-@2eWXE<H`x!(4-9#LUTL+0j7du1P3Z?P&^2Iqi++6!_?^-nYBvuN$ex9vkyxw&<k)ERpj_$Yqt$OPT$eUkG@mcu5fJ%ee5Hq$?NQg_8)S|?d?dvzjse3`+BmddAl1$Anw`6Bk}le1~Cg!eP{!~K6cGZz?dW4<2tW<jFd44O+&1i#aFn%yAkaWC-qAgDlwfiE#3QGF*Tn(xo>L|7qkg35v7U_s41FLeVy59{V5yY;n_!Uj?JrkU<{AW1QgLe<{QY?w~q1tA`JvFA-Gji;34{aT;Cz}>>RQn=FYJDLNn6Pz_P$smBUd0q<-W-L<CBP9YF#$Ut7kec4R10w|EbG9T=&J#GUIbJdtRSsd3>6Fhn2+h%Zzp0Ju?lc8jZJAZ~Hc;ew{+GLIsJ#7YFB>FXohmli~M&ImJzZWO_Z2GShh&!Y_uXyI7;!NjrdZx5E`V`eyPBO&2iTGR&zFjFmX1U9!XbufgG)lBYuj<ZRCM=X_~HoAyPp%12uTjZg6;Cz5uSBYiCjENK_%<8x_Bg?C2mWwv^#izWb+u%S36x#uA6*KRO4-w7Uiq#2?ghBP{EEe3FuLi%*c4PKNKvjlnh6GPn%^YzpY~dkQ@X5V0%N{?T$f*Q1g2M|Huf@vK%{wme-f_7EX5>9U@OtfQW)!>I8PjG_7*<D|D$wUr*!Jd2%>w=kIeb|~ny4^hg~5zSM7<2dt8xkN%q_Zd3vp2(-Ze40*2EbM@LgeVrA1|IhHhJ-D^P8Vv##<n)gcmO%)FMJf;E?&L`&NcG)@~ykp}b5?ZK!)j1|kLc^F7#8IZi5bX~qK32JNI)y9i_^oB$(iYnXaGR{c^eWW4@z^tmXCnG5sH_)okIiA~BuX__9nzg7lGSuT^caoV@SG+K3y86<#m9>kn*MQRq(lNm0;jI<QlkHT6zVl`}<~xr;d!+m6$Ouog)Nj?{DQ<gE#wlq<g>Tzg=W5wu5QW&v4<l(|3<}NW&_=)Xm4r?lg;1U-Dsh(E0JbsZeJK>K&|!jhb~F8o`!cVl&Va+&e((HQRa2PpwF#mm#MVA=G}$;#RVz-T`TW_LEbCf#Nsy`;BnGvei(x;ZHS58N(H$WqB-`nn$jXTHk@MQj0Mgh*8_uV_C04+xx)yqcBpfMCv~!~NA1mZ~Oyei0T6H7;(nlELaHJdro$G=#cQ_)dc*d|;ZAR`Z&C!#&?CA|>d$W>h+?JKuRp+WxhZ_W#d#g?cN6~;Ub{S&8^qFrdu<jLH>*e5S!#kR~a?jkop<k+Q-L1CXO84Z8d>*J2+qF9uWZn0LQZ^Y)_0wnsFziciV(ps!!I=#h)rSYN0R_wUfxb3>(GzA%YTFcI&4<fa0C^{0?M(iVn}r~3;F+fOc9?NM*(GTKMdUxtFSn3oUg2A=Z2Mv6hl@oJs(0{g#0f<YTxS`QQml{KkX9PE3l`IJ^Q6a-4Jx{?7V1}+kiUz){X|(hU!fq|S%}qEeLmh>Y1UogbbpO?u4}0D*t*U*8l3E{g~d?BVo!BLnL28#JwE_B*w;Ie<W2-#MeA(Zvj_>ZU4}=Dy?Y1>2hUHD@tYVlQ8(?d(*Yh18wb&5X0LLuuX;{7^=jolgOE@^$!-~pFI80E7Zwb6^mErF>VD_M>XXQ3=D(rGG92J|_VB=-y?m($H-Ih#9#Puo$3lGBiFY{~(FBBEa}jhB5@HG}wTTXRT-+DXaGkBfyXQqR305N9o2SBbvpk)t%wFweZ3XWB@ka-6fB^U{%hNSV4V*rjAPAf8;4V-T3KbkU4?v~4;$C=$8lL5NJh5hl#Wm?oHzKgHFycI|JFs){Ug!4f?e}Ttn<<q?yQI>T+enpvzH$ABKeraP&8fFaCCNTol6L}Ak}j7AW`huK??in1>0><=XWu-f7xVD;-qVcG`oTWR#MxU9kfw#Xwhbs4&SKn8hw%}+)`kO>cg~&j#F>lQY8SK}fDgyu157`G7%E`^k`2;(Z3#IJK!?BrgewqUXw{w+#+bJKC1<_lxD>_=w2vLkj;7%{O)fcQ6HMnHlTLU5Nz<a*HipiO`XkycC;f5%w109CL{ZypLdVc(J0&|RN&tu}QmZH;6He_4h{MWguCJ75PrxENxaLOT*|YGY!z`%=uxz12DqLTML~GqjXR~1?>$5$(Pqv_NGMp~b_~R^cTug%HV;$jEMCw5a$z!El6-dLP7T*cCH-woXr&}qm_RkBv9Xt7j#M_9AHnPQ34B`M)RmrBh+GER4QTiFJB$CV8*=ZCH(YJ1>L~J^v%N|PQ&a0d^Ha+$}t8Nix%a792f(MQ`Hsf_7YA)4QKBr<K%lD5>U>sDr#rJGZHQc&K-lQ{e@}7aI)Gfy<1Bgma%vXz8x1`#aqSBDlt_;PsIgp<B4-lT@ozkUYI_!lb?zVBE5>V)LZzaeG?TeG~aDNwUDH_C!qK+X4b{$&?k!;Z1$W$5gXi^rEpW7E}9C0_k9<w?G`K)fMvZ9gpLAQrEJgitRw+z}N_p7mJWDjj``$Sa-u)DJ4e|V;g?M$8G@P^<Tq<+Wiv^>N(&;yM&>(&yg)^W3j)v%<1dTDM3aTju})}gM@#=S;@zH|qo^EflY8-t@-6LMaB=M*s5;sAf&mM>Na4*_Tn63>M>SiR1bEcPnZnusQ(&7$;yacBvJ6s5t2AV0tyv_z_9nisg^a-BOjvL9ULq*ojZxy}#Cp7CZw0_bHYnY43{w9{!I+lHe1(fHvo$WI=h25~YPUj;<q=)(a@Pu!yi`vOPDEi9{Sm)0n>!U9kod|DQKw%)G|;PMrxHhyi>V&fg+7_@8n+_`Hq@K$y%aW-z%#koQm33h&_t4thC2$oR<FI-%Uw!c$Jx!t`<9_<%LiF*t<ZFy(Kk->O&34(JGM{>irsN$W4N_=kif{Q}xn2I!=LujL&ySv$SBkBWo>dIZ*HU8qBRvRXjETiH%n3AD_!Z77Set_J>H+O3)>RS8whDhc_c1kU0ySnA7>nbt1wp;s7+#XU}DoLW!GemWCB@4ZMo6*4$4M-_Dyue9X>A&i(8uo0|YkKz*ilyj)^w5zrR0$4(J}eit6X+>Rw2p6P?!RZkIt8O{ndsL|p(%5CgthwzOxh}S`2g!md>4#(x)#dTqvC%0dnG4{@Ge-=>??k@a7aU(RH~<iRz+Welb*f$zPdHicV4RD>Z$J%{`MQcs7&V$B?^jZ2{NKxkxx1@Q%DwJ0#stMN!!z0Qp1E#uGPSyAIO8Uc<dQ|$W79KRaeKp?@LweH+>@Ojz{L0wD0_R^!RtA<L_{p7dxBitLjJ*EVja5IpGvdKMr2>!1GHSjMDhox{4VnTysu~Z=4vI&uJ||QKZz8mI;EQQ#m?2RXmvFbplOf<qr{EpQ&3C3XrHPB~E~pR0erf3%QBSGfq@It)MY4(!!6D>o`x7^BxLus_~-CU3}rwIntVUoW>GbJv#Lq+y(O@4LPP&L6b)Vo#Y77?;O$8I6v)Gqwh)T<o2;BoC+C8B0ro91u<FpZf+x4uRW6(kl$dJ1$?bX<#p8&rjG_uuSR<0(A(ar^@THSn=V}&8h*+T>;%XGcEzC>O`9}SSp%5jR69*+P5ZW+I=6}76SE2Armw<P#&25GO?VY8h;azK?Apv8YC(EspF(3_O`Yb6KGzYlpmOw74}9!B38@e-xpqP%=iIbcxNEVPuK9N4X5$z2>BipYeIhOhip=$_J=`O)FJ4!^3&-E23&QmcVl5pdRxDEO#$cxmH%p56nrJh-JFx?xQ7EJB<TUM<5pP_O5zcKc%ZL2|Cz6=B_6=?nOt)}}#x>KPHA9z@=BvYr!i?YZB)FmIS?=&WXk47QnJq$x<|ym%csTER=r0K**Gyp#2hiryxwB7BMy3y?P*1B!jS7PWP0sVS6Fwko`(t=I)aa7$kFV2#Wshf;Y5qGi?)MWzmftB*1{EmpAtR~h??sSq6AwwGnPf7pwbkxB8^mdGDu*6YfH%>h%a^lOz-#y>w{Ibuw8q(GBcG@->vrEe@67E+I`VaD6_F?JJBG_DLCc|3(I?vJ%tWh^nrAYQN<DyU;Izk4bn46*zPr{b2(E*U=U03Skutbk^X0Wnvy_b~<pK;7zlz~sf@|ygI^RVhNs{NQl=!$DOLJVO8VBiY0cyH@p#mOygiBNcKIz>r@mB$@Z<DGyBg<hdHe8o4DbI>=Ub4Tduqw?kH{nf?;rxqD1S;uQwL`RQXl|OTE=~JUIT^^6L9eBtyXzyqR_#>?OSMH6@^2;UEahH3zJ+cw>g{1pD&+>1QDL_M2cWxf#vI9#e{uE$R#zw|NxW}Potv>Z%2)xhBzQXUVja~evo_w@<n&<9-!6h`bIp6vREu&}^HL8LwxR3SMTMOX97beU%?m8!E5cQ|Lm6~}J5uN<!KSXCOnP-d2vJ$77hqbuI1E%wpjq!QFzMi?D$LfbLm1##^DkTnIUD_L>!86k!MHYDo(`nz%v&V0&JFw}lYVz{o8WCwhD0=0^atCLyL9ag%aZR-WKj97E-VM|CeNK@@wL<3)icAX1>o+gFu=XZI`*!~viIhx<m;$6b?+P<4I!+KK|oQSiYhd)#i?4S;F?XTg?;aEyz2CwT0VSvZ)HDzXLb3$t&}c%e8xRBZSq&$K#l3?h7{lH@||3)yJ&5tl(=8KRwP~)P+dmJ&0DuTPOY0Br<%T48|i@CP~)d|k!80&pl-IT6K?y8%R9B6dxFE7KIg)bCTBn%VLVgy_ns|5u~6!rG^M`uVIWY)O`QcW1lmwEcD6pqHo9M*8S#0(7XEhH!Q;Tdriv3Pl(+EQ#(L<Hic~cdN_Jow09Nvyi~V3<H|g!aZ_>_#^HNhn3G1#Rx#gk$YHb<)!AcV@ps8<$mU1uZf`KacU{n!X!yQa2x>^=d@O&*%^C9P?k&i5HWGv+KPR(|><9kWDwztKk<qPr7%noh)cW4zU*WO!M3e{S?s|}?~@YTcRu^4c=qTsD$4W>qC#s(8CZ}FOzoK@=!ng;bqOCb0fAaNIQ2qlNv<~NIb@=F|>K#PX7mL&d+7Gbr4@29#6PNYh<43p9|gab7~$(P0|Yz)OBj?cGw4&K1>snq@_4gRR4ZO$M}tT%F*OxXEa8&^K?txY(&hf5~PRwe1lWws5(UTI?IyOPYHz6q_jMHU_$vMID~cjF5!ZpuTKKi4mNuGJ>`$q7?=qHx2^4UeI3I;`_a4ELPtT&NMNZ_ZTicC)YWXo$k?3zg(b<&UTOa%J3*{YUm&?#!8o&c$;xVAsvsO(U4(8=oWUFSqHo_%%qT*3rSm(rWVMNsXYWlIpf^<H`LiE<Uf!1MT}Gq*<kvYmu>)=TeJ_W^So$M+Ri$!Omi*6(}K;!ittqEZz#4FymF}cuWYw6Q}K)-y&`G*ob!>F$}c^-uG+HJnx#|bP==JOi_|5FKIhZX`S&Te7a{P%$(sy6==Wj;)R=eRhH1%tR`qn-iOOP-AX1870rn(EK^pj8|5Jh=faiNIr8_iK%w9Y)_H(q;+9}yw|bscz%<2vj{akKm9a>Mabb6=Vo472AsG*`Y8cMYYwrTPkO#zkhO_C^#wAwLta5;dOX$Xbx(GKvy3(Evh2~8GJJ(G|(co06{(PuXZ-k~rAKvHww@LKumV~?)-?=H01)X1>_ttq&vRUw%ne=w((%wBkWm<;ofPEYUPIZhb37r=3ipu5)<cE1@=&KAM*t$e=VD#;frZ`fevSc6!=U2o(Uh`vDN>=GNRa;W^jS8S*_W+@HV%t-3Dez-f6F-aiNDB6-Jlv^IwDno<qGkr8zWINCVP$1tVYygvzSVU*%9@icNd}i%S|Bd&TVjFtYf><Yn2Gb?tV(EOO}JMVK_nxr#qx&;7T~CYGFZwV4qrfeKKw$ud1f~HS5;Na9K-`>njuv$KjMS_U>8E36Z1`>EOBYZMjX6i=bTi|Fs)M?mk^mIh2yqi)WfNt65c&uJY_LM)-WJKuG5`^{DXx)eN;!Vz(I4=nn#843KWAG28o@E3hItTT&=9EFV<*9C4%!3%R)S0Ynn_+BRy#Q9BEAu(lcVW_D&d>*Fm~mwr_pJ#IS6`k?>DB|L0=e*D{jVVQJ$w7VCymuU>v!TUF{_hSD?_>=P>WPn(anWU#7Zv3Z-@pIWykaHwvFa(lR2BLVL3c~r;YRsmg||F$F#{bR-_#h-8_u=Vqiee|n*VR7?Z^A0@Mx)F3gEJD@t2%#~s6DT2<qokj-E<?l5tt~~h-qO^{@HicaTn%at>X__wUOiZa6|O^A$Q`%t=jh4dd?!cfGJf?fa&1y3H;HwF+;^Cz%$fupfnh3}-%WWgBW5alQRU6jiIqEBz2z2fbz1O!Wu$3r>nv#Bb*Y!5c5$aI)~X;u=kJ|Ai!49s>kKZ0*tfRCs(%!P?bx}a-@4ZhT4V9E_nNiCyWA?p-z(8xp5ML2I^gZPyrzQhFCaUIJFazcQ;p;<eFZ;!=GZjsbX}__rr!e;>NjsCE%$V9A+bHzP0u&K%A{;2P_<FNxB`aUy}QjiCtwrn{_E5EMtAI|D!#U}9N$~c3wdz9Tg|Euf3Iqr&3LbUEtMHdT!}objf%r=NrtEo^#M=V!8vKz{JMvsvHMG3-yj&dD{I!xZ77|!8y7Khboh<Q0coEz-1BC~{WOYTs+HcCJ^%jr`?k;buKYHXWz~0jzd&@Qs@pNOt@f5XE#Ng)u9F0)yv~ht^Dbo2>a$$U)HDyv>NlS%8Y|Jauu!mH-flk<WgSRV>)2g+_d}?)Tth<&o7xJlwEaLpwXW28puqG@l&}qUGfKF#FIhtV^D)NvKy}}}QJ~SVs?BAZDuXrU`<3_lNR^cve_X!O;vP`eE#D7RD|-RH5`ft-&;c-M>3l?J+fDV4XvaSPanZZS#t=@y-CdFtBk28|FXjG^R>f7cka{h)rwwTb=ke~tQT?;fyNlZ0NBQqkRrF8BenT+0C?Gq`EnPnXD6E<waWE$ZE-v`!km2`KfzK&d;oe(46P@9MN7*@hn(dZ@^pB|iI5W(2{_?It_FML?10pu}N^SZ);)UnSFzyAdf@h{O)!XpMWjqEL^Ys8EXvv2?HgIQ+L*$f=*<Ho}{3J8H9kq}&lSGc}FUbJ9V;Ith!ww*{nYGBGXfbi#CA0S?@`h@@Yw)|_#2+r-J4gtx6smWMIZphMyx12^xa_fp4wDEfF*Zw`4wI}k9OM7Pb~Zh#C)37@_Rwa8o^{RN*fqLjQW^(Gl(l$#?fk)waE0#3bAG3G?sd2h#0JAmir+SjAl8e&(hk67nu#-09d34FnTq|EUr%Az0Rl|(bekYO2(pA3^CGSmFQPf;_frFa0FA#v`?)b!spsrGU!QQn2X<&%Y&Tiq0wQn!0+E2C6BBaD+RIitV#(thh&NR|^R>ygj~~|3#WKk`H|Y~p(q=;7z+6gDuL*ZE-9mMsfZE&@f07pPiKCe0nM&8nnYi)3M-B8U7#i^5sHA<P^PM~bUNvlLW%yMqW-?Uu#;|IgDuAS7eNq|?ceH||KLh;}HBlXOp<}jGg5T~*GjJOyEO>hoJ+HyG@qry6`%YlbLDf0C8JgnVy91@C6;Ova3k%QYEy+&x_noxMY@`NV__aH&yLEl)XElN+o|-@fteSfaVLj$KS1-&O;4-i79!#EERi(;XtJn6x;2%7IO<yWrqmP<hUpJtw`S15O!k(f5@{=BDPUC}Vu6AU7ScC;~ocB!93fQo!b-qGsMI`f{$?dqO99O{xRNL*sq?f?K|0Q2HkLY(qZr<u_6HwrO)qWSih<wPTTaZ~~?$qn3gQmOd@UA+o%?_JAyLuK6D3$57Y6zK_^^OZ*6s&d~*YNE8%=7aqm#Unc%{kpR3hLC35cN))er@;TBzw7tGQ5P>k!y~gG@Qu7ro6>}PUFN1v*@YV{$9i7fqBCdKJ2Pb)J*)Jxj;h#`%V3$y>|b1VoFzUcMlW@)aYzqV+w-18l++!4I0h?Zv4a?9(D*`>P;sb{_SJc%^m_xychIo<{r?5aheME0`2aZ(@nS6y&>`0^5By@<iSdYH5*A1K%>_5I#ll0;x9X;{{Rp%2z%F;cACTt(U%>5;~XX_rz5X%Aqmq2b16ypZ6t?P-G8(@MJykp>OPgdSBSvwsoX<+4i2*OLSN9R;XfQ8heHtX@k|ilbSenc1=o_r?dbmjP)h>@6aWAK2mmR*mtA{m_-xl3004DZ000UA003lRbYXL4bS`jt)m;5@<3@7-Ur#Xy$0g7vDT$KS7b$c~>y;f>_Es*f?5m2b!hz&agaraL0FtX!bgz^5$djdi-7~-d1hrc4UMf-DdBMSa^z?W4^uY7HpOa`B>4}<$^q})XrBhX8VU$G4t%~O1t<F`LOjI$`QKsT>q~l!qlXRT#&EwuYozR&3-Xac@{(PeT`@fF5^q&`<{?5)-nBD4vI)`zrrfH_a$uchTQ<W?yQE{*GBD~MlIx1%B&2pmO=z@DC>AG{Wqf`;BQvymUb)rHg&rz;cQ67zAt^8Q8bgYg#+;tr0%P>Y)>ZlX-?NFH})9+CFW%Q%bPnxh>({&(SX}v|56}&pu&Sz0p#5&K_p32wJe67Qb9+$~PXL#m8v^A|5Wc_XtN8_llyY;Cd%?Z(?Oow@qch#*<q9P=0(xyktqDaSgd8bRrzQ-$?^^{;E#Eyvq20^?=USugjOKbQm!ghF@X`1#>z0zYf*dM&;l<1P4@qM+&lM?j367a4fn#T8CHI8+-B7ze@JF51#Tr6}(ED+t!x&Rm3JXKL&_m#mJ?RTsfh4MyWrU_T+GN$QiZ%KUb_0<_oK<iD^>$A64Do<5Jzuu`MqG)5OyoiWh3?{)3$Gvn}ES7}=uf=&^y`k;q;77F@Sa#^;cTqy9%h$B%DeWZ8^B&f=9D5tBbYrD`>^og6uf&emRR_X@w0M_Ddq>QeaEsHazjGdrXR2WK21_0g8|>5n-=qogr5V-ftGDSg8yoSN(Lw|=aXpQZp*gs`N3@=kun{c}1Z>R=(b!st7;2@nd%G$xamwSTA#rA!Ec7G-qY|QNwI#?O7DW~jXX*Sz5${C>;Xo)tGC9h1GS&b;Neh}hn&5Yr;L~am#c6TSU)*<Oi3=j0`cZU&OwEeH;&xAs(s!GS^mnd^MpH27WI10D9*8sEod0ruNz_*}o#_)n3EDx<0_unGL%QR96~@c3pnai1hUO$t1%?*uR6#UzH6l^T(&a+=_#LEE!jm`AE01X=7@O!ZA(AHY$1^>?TclA^?BqJuV@%(rl`~EJ8c#?h!%@tO<{c)Q2Z)F%ViHX~>GGu0C?N$xf|&vU-lzI*mXc_TDx;0;=wua<<dK3Y)GExP5DM%3m$TQwPiL1`LjsUAsGf$T4m*TB-uIp&HQ85}I){=Z)}+O>Bh_jN<>65$VnEOHcA_~zP`~AAVxQC8K4scIy^o{O&dy&i{&N0C4b`=m5R=lDJki{E5=Dt8R}ehNfOoUg95*3s5hQp7&LbIVI$xb#{&0TvmIoO9jki`m%d@N^&qm4051xddL~+rCU#OpS)_V`ZDy%tSjg$BP<KoTvThgLS;#{>lBFc-jGJmhZUaiW36jem%_J0tuTMfFj$aitb692s;OM4eTRt!zje5Fb1X@b4HpuPz~!e)|)!gRm*`Rb>iuig#;EAcDqJ21msh0}tRr$J4BXPTvR(VDq3G%{Pk(7<j}eL;fxdw8PGkM;*U=n+)djcE%$kLv84y?*Vyu}@zscZiIC_2VVF_})C;n}kKU$FK%t-aPX}OZ#Bki^FX%j=XMN)3)|Hc8BYCB)o(%64+b|A9R3$MKrz(coZok5|Md$r-Sjb2o`A?OA~il9pi^@c;UFC@IK!;`|j$;Ut0DZjzLrx0BJeiY<jWT^o_vA%C8qCJvPy55)p6tq<{O6$j;8?`7gYtwYNc<1*OTwq-=BpuqJ+4i&-{UV~l4uzX6+HdEeQ2dv$s7=7*12;pqvnBY+HECVN|1@SU9<QdP#4APwuY<3y@*2y@4t8d2CQg;p_tL!GlVgC6Zd922!5%|UY0eadvJzlDG6L%U(tXllH);m~N9lajGAT`aRi9n?GiY3M4kjo$mVcPQ$;9dj@-;l^098a}yZe%L4R^zS-s4DQfZNYUx+IK6=zgE`<MFqYjSZxe%SY9wm1p6;`ABz?&ttXlA!dl%Go5{(PrDA^&PTf>_@paE9hR;>eW70gtvhumsZFgMRl=eqogW;Wx97DsSU=6I4Bgz&>n7BM&hdDOoUY$xi&e^7hIecglS&1Om(PVkCt0eLO(GfOaw{&GPQs(m1(4~*aG``mX`U{~!MaCH1U4lv+s;ndBwUG?qTy_fqZYz;oN|1V6?!W(51(HroFYxF1=e0YCCekb_wJs|eI_W||;0e>Gzm|>ow2+U(RzLO^_;qps#!E)hs9vz|qXhsx#L|<?w0^o(Cbfts4M3buSRMJvhSJwW9xRiZj+E@sULZ&W{HSLRh9rl&&HdP+M86CJm3<Aca^ue*4G&yD6k&qil0!|KBDBf$BlY8chU*XDLX~g}^0BXgj;uOOqM!H%lN^w#-QvfGpc$F=6#o|y7*@ki;o$6x8&TQrOz>(GiM@A27+|xd_(K{z~=D2p;C)(yg#q!xE;hqawXJZzzAYnE)_M^c8;`%WFTd7Y%JSI>w@}R<^<ai38a!t5)dBLLCtW8q~*7s~KY#qvK?`<qGPUmy-@=Jywi}Rf{kpvd{HqC6{=ms?iLNY=E-1$>5-V9j->co3tJ}qt62UrZ7x%OC35~wV^o6h&AGmf)HX+t4c29X>)k?qI3QABi%ybo{_h-oq9z2qUeM=z`%bvEa0tr;kMm}oSGfff@~+vt`vH|LND<VmXAl#EMu+ZHgngSjSQhcB6>Yoa~J5+;EY<wo`E$tkCVD5jI(ll}iPn?szw&LwBGo0rYcWsLe>vg((ESvx0nfkH+L6Y{2?7YK_152Pf14yGH33gErQ{=y72Z?DnXkJE6H`?08?7?gp}?k~DZC*yQNtUL6U#kBWluX6)XQ}WuwV%Fz~E2lX{R<3VotuNHSh1sM>9IPppAKwYy60-LsWGO{V2}k-i5$PWsm+Ig|{e8cG^d%CNe?R!={X3==c?e|9)Fk5&kgP<uj&j}U(?S;@;??EPZ?Dc@*|@LA<kpjp42EQnD26Ze<U}5@Xdw|_ZyLqa)m<i>6W2`dP1b^Y5v{Sb&ayP?@4URYczYGR{Q0|om$2*sOv|cr;GL-B{yw4#YBABYX?%ouUD!BCjh5p(j(DfK7|*Hz35gj)E{2t;y6`KO2F_LQTjVG-Db^`PEy!D>8G}1(pxsBprv`4P<W&R$1p6cZzyukHVpyb%ib}Zl=DG+u{Hf{XDa}z^fR&F?L9$1$?k!F0T8O~7p0+F(&2RS}vg_SwvU~H`|7{^UYU(mB4YinBM)Abg@5V8SQ$VrMT`mT^#M_l+HW0e6E<tVt+C+NVH7!q*?IBmgqj{g?!I0AHjnhRWX}dg}6Jlp+kt(ucXbhn?#C%pcEl!_xF=sU&5taFnSeSEo%Y>87b%?(wvDYPim?N1${1e*@ClenG&{cUhCc8lY%a+)KLy#8Hr00eskrJB^1r;C^_o#KiEYye8BKvr>dEYEmdW`g*l#VpkG`9W2^w*gB#s)O_F)TMQlugJCL-TJ}ef8DDS6^*+^*iWMkRSUr-@1v@J+bxya&Q|A44h8ehY<@N9}F5?NU}X$(0@0)Pb8R#ew`1?lN`KQs8|ht2rg$BK_z200ZSu!^Etue?C)m-k7oOvz$Mg_E@J(W@FlvbTLe04r>8paIT<)anO((tr37?65iiKDwAQ1N2Ahq8*4D$#G*nB|M&`}Qy_IT{PyjPSQ>!tlnw*>&nQ!ligb+#3i0s0tDhEKPZWy38WfJ9+C?k|UtS65^qFKo?k_x6&&TdRtRfCuF>p)gc!GfOnG%*x#bJi9`BDAz!_8z8>zz*$kgIJZ0aQLZ>r_6MQjpURjSPeG$$Y8;^sF)!uHK4I_(CN(~ZD2PUPFA(zV3SB~?l3*o7|;H>F`Gaki4XQuJcbbfx2xv<B3(QMALp;07Dy9m88mJpkDy~1@&HFLWMQ#8aMOmp0Ite+$Y;vTC34D;?s=L5DQ7cg(1Z?LJ0L9CNN2H(DK0&N2igHY<-g$&Niv=A&I4HS)5=>#*s${fxCfsCcp0^b8f^hz!V?J;)HqIa-CHhl3agbp_(%z8>sr?5WB+m+`1P)K6HaK=RDZ3T$nTS47R;lZBHr8f4VZW2PK;;d#<H$Lg8fbh)w_V3`J_@E<ThKh6?i+4z<wxBj9e5F(6Asls{HXIHUewWvWICL;$V*t2*BPN1p`0-sHl4=DFxXN`UPd<ljtwkGh5jI1lYkz%)UHn+XnEqx5|5Ey#u+niKgJ`9-)CD3Af1{s@KC1WQD;Uq{rn1{7HeRK-fx_wry>CvE{}{Bku7D5%y9FL?Q(N?49SQ&ooN_;dg*gM!-G?z1!AmQCh#7SP#97Ir6vJB%9u0&H6lj002I0r2c?`s{2P+<{x0A{*ZlgY}1FptDC5hT`}ia@Wh@n=E`IQ&_Pc0d_Gzf=cq1|6mOGL)ZhrRlOfqjdjd$T(88h{og^h<LTvn*gT)PEo*2b_YTwH-s(rbNxZ257WQ^|3kv4_*WRPN0s)4*JVbocROCnH|bdMaZ9;bwRuCqC*TQeGmY6|LPi!|zvQ#|E(El3dm!rS$|Ej(Fq4DmwQ%iW9|R`Qv2Q=D3SG@$b#CV#KRy&{N+P9T@09Im|xap*=rq7%9@<NX0Iu9`yjk94ZpKywPhA(z{2n+AVGgd$3od~8x9tI0<~P31bC_Lz9K{;SMmp-!ZAZpbso(-zQAa4Yf0qHFQ?M_f$&m7>g$Rnq!}swe8o<U*&fUeO}tA0%m(_e;@UkY+WUw>=mX&a2q0J^1sQ2cY=dk~iQ|sWv8mB3)2p>n2MtK5JwF;rKrqRJ4FrSJv;Do@M0<t7@aw_z>9EqS^`|IJfN8lEF7ZL82B<$o(L(%g~8UfXGUX0FrQGsQJu~r}5ttvqgoT=l&*53Y++PVv{l}Z%RB`;#d@q-bIV9t*JH1!cdKkL#4)0At256iP`H7NMaa7o1P=mLZ?<ptdWbe!k`KcHl9etm50lBWK`s^u}cp~##>}y|0`QLh~*wPl|wb5lL1715;4;zaINV`c0l#o79sl<LlnipbEV+^sKp<B3Y0BLMz2u^W%G@IwM7$b{I#Sb9bdf6MjFnkC3Kk$THM&pRI@AOGIYZO**35v&US7Nk?_Y%52Er^TfD19T_ImAiXNP!Yzg6uq*NTD)yuT0?Xh;qH`*`Y&TyVi)T^_rv*6X`#ZN;6CU=1PU@#q@-jq*@ekq4}4W+qg@ye^g*UrEj2LsRBDhgMn=(F^9cu&&C;Xdc<#VKM>DMytP2@V>j66=MCE67$yMNY69Q^nPP)ikyQ&@?fW0Wn1|BfFtROWE?%0F{63{rpO8GG4A1)iYBB8lZ2=$$jtFUttLLNN<A$cuEH|6;^6BO<Z)y?{JWTHSH->rH>}{bHj%+&O3oop&q0JTAVnt1!W8sdmZPjA458iW*tX2PloMPjLvb+TB^*s@H{E3>5#k!%Gsrc8Dy=O83Gb=CUC=nO$_<KJ+?8p;IKOCsNT1{#shYCVk5@KzB&_oLk`?BF}1;_5OtK2@|Bg@GT{JOsvW8-@_O}ZBGt>hkd!<XO7?<@`7l~c93d00%`fg6#+eQ$_gpQRW8gtw&S-{wxI|lqCF-&vst)^F>QY}10#lm$`p`bTxd>jL|8oA?{+22f`Ni`9eK?dd-Zm3nc;Fe7mpJIGt6uWCR@XgzTy@ne<KdkV`<`+9@RFWhHvOqBIpj$_B$IUYq&$`0u<=v(Jbmhceh;h1z<4{;K8PV_?d?fn{JkpeX@!q1ctFzHR$pzLyhgkwl8Cd8`cHm%DHalR1!T6aUyZ_IJTpN8$8#q1Q!`U7HNlX3ir`KVD}X<^9>+};MAnA`ZR(q{(Mc5zch!hsJ!5%|xNhs^bws}7OQ+?GTB?}e+=Ll&VbjVjY+^^l$COT?lkZ6h2G_}MD|SUukQA5Hj*?BirUzd47?e@7!MoSF)R~yREFN&BMz!CYo(0Z4?Pk~kUM8rr&7L(|Gq%MkH_%O(vW0U`BOZlerWh-Mz@sdwwnex3LqrtyK`eL21rTvr=jzZQ#FG3pD#MT{C(~Di30W08qKjf-k&(ts6c}^M$hK5zk4YAi_A~DV8XI5Giw04-jk(`eeB+W9T9L1C)vvkCgZdroaGNq^snh2hK=rJbtnHLoauTj8v$RT4eO+ordaSEO0Qug^&{GxKT%>7A=o~K^!e1{ZWvHqS3EPsPLIQ;Gw2PMAuG-!0JgSG$Mw>@o(pqPJ4UfgO_dXcUa1VqF#P+4YlZ0{&z-19W!ZiCJPiKLu1d&9o37_`%#&X1!<>_?Vqt>2VT}o}r{XL>pbhzBe?$p64OGnq?N~;4K=b4K!d>Eq+j!yRXJ2)$V2-3QFRUMk2*y8|Bda3=LirL7QU`xjpo_Pa|6{@&~>e}JL_nnIVJmjV}!WN_3T1^g)5Is~n4U-y6<L`67IF^1Ddo?@OBe{y%ttS!ZsVPZ=!Hy&H3+-h?aV`!zr{u7h?voT~=<?;e!bWeI{(Tu`f;*?4nlIlC4USy(TVF>!wPvHJ3f6}$Z$<_Q<)n^iHwyXqaBykDc1I;ts@_GYz+5tMd;b#OEePh-&E=%}`rKKNVWq!QU$UI8K3lDHvSl{cdHUdt@nK04t9Tl~J9XE*oL}D(^0bFFoHe#=k%yIPFjVWTS1{XxS3ar;OmV#M!j?Bs{OxZxw`uh|L$a>r8R~M%pvb+nIvU*K;}Q!cZeX-&s8!CGw`-;$o9to-3)mIfa4}yr)I_~9xx0l4Z|cz2N;03&AoInu^hepP4r{}^DBLKmDw30$H9s%(yb7d#LWZhm%GvJpJ;MIbo{jhN;+|q$4s?-ImU9EXPMs|0BV6eL9dk{442zV0n))_LtdKI=4ettEsf%>d8{PLV!+3hx8w_@N+-|?$H%*88yUOSKI<h5c(V>5k?uL;dpvo}j4pnQqpD#y#=3W2#*WlO5&DZ|~-Q~eC(Q|7EYq9Me7w<W54MMoEHlX>dqPoVtCoU7@3Sa{X`5z{M$1VAocz{e0o>6nNkPFuQyH+UZmJ-@~3Vb^@UgMs840Iq12NwodaLNh6KP3Xdl*pzllh^FDg#CTKOY7s2$4mq@G;(o0;M(07g}oj1tvVEL0`_d+#Dn#_!e3nX4sJTv`(<&msdU1fU#^1FC~bAjtHJh!941<u{##Ni$bOxC?UOFLr44od)g@TR+CPJ`5~<~?wYq1nnSu}T)VfS+g9HlbXbbA8zc1?K^Ve_Q)Y!)p8p_m;3_Uq%HMuDP=~l%gU9&}d{mxu(Zs$S^1YdlH=NU(%{x};S4*VAW?ew`?TayH+FV(=&^m5(VtO)jEU1pQt(6-IwTzRLNZwAxyf)$)7WQ7UlxV>B6rRE#Vq#IW*=qsB@ibQ{MnyJgXb~no3V;IUme80N{v3^8e&v9pc3YX1wYq^WybxVXgg$QoOsjeN$3>vRLls%ZVK~`VZl;~THF2LTH?KxFWPQ@(=?m6F7e?dybmK?D{B_`sl<H+%`?=nMr3Auq#sujeC+AC7_%Bu_X<qb;b4!E-)he0Iq>@dU&W(WhYVN7O8zex=<SxK|&D!1-n^{cNMRZg9cEf#Cfz(>>eqOlvHtySQqL~VdiIC`ZC<PceF<2N$`kr9-#C}}Ozy(jjw6mskTiocdZkEbRN4DXh!%&Vl@^KiscI;`$-bnTT(=l;hQG;GCXx$y=zTZ$4|kSBWS;DGrMycQN}9^UgM4cu+vqb%Hop;#)`z#y5S!G86%0^g+1SBLocNTk<<J)~S<`E4zMxh-K8PFYyCg<9wKiz>)oAfxN&`W=c_NmI-zj9zA=P(JBkFUWMn3|pD12wPhVr0qK8ACiJhis&{AR~${zxGndDI(_w*G%rwAWNVdA2!&B5E<s5Ir{s$hl<c$d?Kg9T{lCjh6^e$n`$SKjb`i2s41)pYkr?Kw;xY%t4IXThQL%ShiC<yT90x8!b29@T6pF`m5si&|Am@QXa4xWOCKsZW=oakr2VKl5;xvt8C~`iWWlKYvh9;9*Hu2d$k|eO#u61c6lB|v<dHRf6z}fvDQU(o88qBh%DU|8nBwZ&smXo`k^YER@k-Io}vA<u}ujQ0Pms23>_+WtegpiM?#XFLc2E{%a_cYN^PM=VG@sHNGw3m-#_YdKd-kYLDtUE<5^1=R}_umbUUhLQW;dX`>+;&d!ksgCtBRj&%P4$D4NHgI-Ocu;h;2)QRrxX?K6J2qS<S7N!LWbwlEzQDltZS6(s=FweG>CY?{Y<4SzO05Dcv(fS5GRpSJ%-TS^4E?KlN36`=WHVW1W|N5D?Cd$4j5@?eBhDYMv2Ec^LOfN38yLGBElZ`4vxP>p|SMg(@x0WsXYe7dE_UFltV(<3peo7v&s4d3EM0dW0zX+@24w5P+N%T>Ow|&l@+R1dx8~&aQPM~=H$txblJ`Z1m(tTB(z;{g-&$FJ}RFIbNFv~1cmX*Ej~`PQz4DBNafi_X!#0`GLkai4%PAgmy*Ka?#xoVIhg4G8%I!B6fpQ`E`Q(+KLk^vFGE@W`aFDNXtYI5An74)48B}8Y-U5`T2f%6Vf$QraR?Wog_*wRLQlg?Qdxj+p_v;U@_jr>Ix2rP=sX>w@TA{IS#G|pXFf#NJM6#cO=F5UPwfG6`QjUSp?GI%xlp8xN|<r-C^d!dSIbOc4}a8Q7ax4ci}H(X@Pq8s$1-&fnWcJ30^2i*A#6NrK5v(+fS<Upv<*#@kJJmkJ3*?CsI;4x)q>VS%8XpavySkw8l0x2CWwcW8FWsfTrg^OA}90LH)Y1bmOSU?i+=JK)=MB-j{Gf$Jz#?Jp4n;;H0e;UjbID+87BXxK6za%Xugk_sz$pFV5{l{DaZ&L$89s(4AYDq<f&)Yd59hxP?3I~Z5CL78nr^!+4Vkj!}URXp*LQ04yXFwhJ2ur6QA488p_ogr#cw5Sr)J?`tkudztWZ)h~(P}ku7~?3`oTx$^{$623#Z=RVVLGMR0f>$!8$&P@b{q#GJZpG}gPebmXRI;2D!RHN*1L`O%8~I{yCDm~vE~a^y~lA02n}^9W=Qk@;>9=}J=!Q<H0360pjv&z|*aSC&47vK2L(wv=WwrbB(bnQDVQA&doFsviW*vq3NqX>?#d)57|3Og_4N%d)K7`VJKkT0X{Nz7b%wzNAqze98+Me!L_tZ2J3~C3@VU%C0u=nN>89Ig4s8!YR#HxE{Ef?0*1IO9KQH0000804ctgUG&(Ugc=3_0BsKd00{s90BmJ;Wo&aUaCxOyS#R4o5PtWsm{lJtZ5=0Z(mpuI0tI@YKsG7TZWq{~P-%&_xt2(Qr0m8;{`<}hbvbFeS6*V1-wfyY=5Q267jh#D2McRTF!MiU=G8{RMmaSv<bhi&4MMxEv<~9jWbUvKb6F_8JXqE$my<FFM?yx!X)=M2D+!E{7Bs51qe^9K2LcLu=nVWyImnH46Zp-^92UmnnS@nc3VkS+QhV^y`JkmS>=a(f45mlZ7hv=xilWizVw(POb@}=OoI@PBttz)t*womx*15FwB^pCCw^BHtk{kS07R7D<O=Roti(8qxK*{c)t}6V7<}O#^EE#?Hczt#GwtLstRUzXYyRZWcRA-Y~;K5Jl_q8UYi<5!XYb_;N%x}<>*$N#`(MYpRGgB18&W)CIQ^@5KWA0LINR{<b0`LUd;~8)=VDn;hd6izg{`C4{@J{eV*s}4BMO`5=At>p*Dhd#8jmZ!?N1eiI{2cGnPB0lmW-yrq@t{peCOD-t3Dc84J8|u#O-8S-U;cjiZ}Y=uHGVvwF)55LZefQpAOhu9Y|&ZBga&Wba*5;`jdHmFg>k8K8H;2#0{n{_S|1z(o-2O~W`Vxl0<sGqhq!-5l~tk8tp=BwT6>o;#YmHtzP1|X#uTxbETxa5fQ*s^Fzv&OMpgPK013`^;?-#M1l~(~K)yj~atx-aeN}s`GG_ed1y+GTLRfd`JPMInGa$HA%hISEFgK_^4*?p7lsNRDL^V`cqy~dnPVg-)N(l$QG^Gq{dF#3;oE&aW17M-7^J5ay9R9bmR9ZoWnko;QDWkB+uPj9o>v*BQ%6t|aaQKY3LJ@bi%CAU+lbu_+tT6cK04RS3qH4Ysx06xJlW!q;yOih>%^v4XGH#K9Ka9Os>KXEQgY6_5fT{WecF+d~_t+1@b>A5J+qRU0Vf)>pM}>Y-SB!elLIyytbw)i_^*y$$!-3X8Id?c}C=7YfS;QR6H{2uqjzgZl`}O_ByAb((%Ue}<RFQLGCGeZT5GW<Gi1|Svz*!)P3zcxx&%H5CRT3>zFD!E3#bOMVaf*hEODXN=Z$#l_U$CFPH*t`$-*)NGGdMmxI=n=EcN2I??1fS}N6mm){zZI&7>kV%3E5KXwKiLQ#zf>7_8*7%jc_ZRS(VI{fJ3-KI>NgW`GTFsV|STj4Y>rn4x2g9Ne*`H0m)6#yW=lB2F9Vb&<AGqM0r`dxN(#IHYlLwS0BgXX8oCk)&vh?*rvEwtl151eDG-;{&h+aw;2MsamO2KICQk{?BMan=9}GTv_fegb9>q(y=JUq`3RmK8alddy=;l}&{?#z6+egLhkCc9_juT8@wA~&F-?&Q`LL-!b>14id<wCkVap5ygG?l9;t^A|EloG(aBwrm06y)`Q5<EN27YBtjg%%qexw5>EX}cvDWn%u?0eU;GL}B0wVA-F>9FJbu+nVB?LS$NTIO__j%cjm@auykh*IkrW|+w_rc`4|w9zHeHK%#FakMlVOy0Zpp?*9P4Ci1okakJGx(rvFfh|o|q7eAKnb`F}7Y)3*x9~8Z0&_xEyMEAT^<}qSs>~-;^VD0yP;B6nkcn+On5<k<Jh>`sC$MiojHAlfXZUP2##0;yIh}tm;)IDpEW$w#j~@Eo(f(n|s67t$65bsGu@)WmxHQS;5W;4g={AsYM~>s<|1sbhbj#(VWMJht(bmu^((L#V)nKG)<S>RW@u=~2A3JW432(Q(5b=vzO2@QTl?*En-u<^7iuDvzlpiR2l*Mf@8nF`;L)pjSCqsCXZ(?EGMa!ogfOBe=Au=djoHR2xATr@<Q847*jm4d;y_xRapr%S#f8I6W!H!55N)$idAosM<8LOfXdpCh~t@(c&z`ZumC`#IfObh1Tj%~K|LycDc<_AH1d~ll3PlWACWvkE_`&w;(LeOh$%o!Z<G~Ccm{+vFVK)=3fX}<P7qpd?v>ZmY(SgrSe77Sp=ou-?pO;hyw0c^Sl3wizy>}1HF(+<zBV0m#5JR1E4P)h>@6aWAK2mt4PgIyaS3*>?c003GS000aC003opa4=tGc42HTaCxOzX^-2;5&f=TQ6Uh3^h(s>BU#0Cvg`E*0VZo>XOp#|C`5~FN%Zgvn;J=;nf&&=>TVvAXJ&20Ffd}Xx{g<`s;lWZ&Sfn&k|rdtMY<DpQsi^m7JJ&uG^Mzp%Vcx$w|AtXqLPY~EJY=1N%dAzR28MtzjjJil!}#1W&G#C;AbgfMOiv7cJ){u%E?&2Q~pO)<m9faA~Vwdw$4(IL>_B3u&_&OHI~^*#&MEw6z!{|u4PWE<A4=~pJY{pYFpHPdGrT^3$2$*m@lzdK*a_jkf@A{VpB;OQ<Ms&;JzCdks4>|C@W&A>f@+PMeb)Y;)*zQdgjdsH_pDuWbVu<FLHTnL~kRZb|Ss4<h2wjT)WM8u^f`qlZ@fNlJPAdsuRev#2pnC-8kwhDIqq!^9Mg-0ZOVPt&_Bd<MkH%wnZ9~Yb?{NfLc2a1(f0;rP+{V9r+$5HC~rRRV(`W?Q8n(AFruc4~Ry@=!_VhIlXgr(5&mqBMrIEnO-dMSk~%KdK0WjQSsVJ&S6Vj%MrpEA$gP*n?%(~#JF;Fj1m5`rX*wH^it*Sx1uINDidi6%|vx2pgX25_(1z&hY-Q2eNt~Bwnf(0yA-Y)E-23*yiH>OvPyCRc+4t5F&S{iP7f4SSK26?SrzfoaM9Cwhrgh%<+F_a0RuGgp99FKNOD@INjapcKfwZsvqtKv68RPM`SdG0_um&26CSfWQH1}3;-oSp86w*pXC^_3N+Mx3n8@*h@&2{Uug8~Bl>pyyd91ha5bK(}>=Sr9a2#ilWSl`bya8R5Y@WG7n%{*QG(YoQRvt+x%FDsv*SCLv^Ant3I7~Z-NoWwlFGExQ)q#ZvrlPYPobR)Y<)4<cJ>iQt|9o=+@ta2JoE*c%r>FYc^;x^SU7GgXYZsq6cZ0zomTMBb$Th8HNJrEjqgWPr$mIs6&8x+cf`F#W;mPx4sihOpN9Hazd3u%WjTfN6EEuKyuafny;`|q)cAZ@0j;G)4lU%_V>sZW(^b^2Y(kpgh!M}$zUwXdUWv)lxXd*p1lZBakga<vF+QgXL*3~DilU@f!7$q(Pf$)RrWHLd(=w89Z0t4DGm2Lfe`~3Hyeo><mL`g}GRswp>$%UdJ3U^4`#PjKgWWAP^%p;H)P9(8ujE%gmn7l}o^qG|!(a$Nz%j_6X%1d7;QB~r|u4*j3VSn}5teW`qjoE|>i;K)hqyjxY#JbDD87To7O$BCwURiNQ7AD1Oq%?%bT%{Z7=3bZ51X57tb2uAWDHoVAut%@?>vghgu;V2i7s=9Q^QD$adisoMUzDZHV^_Nb@uA-2on%zlFkQrkE)t;&B&l>)2w~<w_q>N+fBOf1Z?ldDi`E*hg{s|yPJKEH(3^&|50%KuR0d3|jsce<lT@reaxc1;oFAitT=b)yzJL7&Bu!^ycb0p%``drd;E5{IYqViaoQu)-KmPS{&L>`x$I3LbEXjAZROb|^iz?dch4;W&KlwO}RZ+RUgdbobu8*Y*jD(K+>CB+@;gOBU$2MNJ8xg+Jh4aDlIEf7~+?E*|!YLsiG}1`_maR*a=cUgW+RELx4)Cd}-1olPic&7P4^{F%I~)fp+*BeCeyMiSvi59`>pd)6lyw(kStpr)!I^Ov`ys7hBdvnzkTP)y6O?K&<95JDb*OM!N850n2M%h#$T#7>NY~Ofvs}*$43;^Qm}F5}@JZ$Nhz^U|N9~o{70D-Te@}lw^xx2`UB!OgA&s|r?yq;bJ_~W4nbSJN0jyLAn&TiohD^1Phlg6ZpN8~-VTgBnOJGhPZh@Dc1-xH=n!emCXOPHQ%-z$ICp7D~)y64*C8DdnsQMw;0_E2Y(7vi==~@_08#6jmEuyXK`MTlZFG>+SVGe1Mym;2u^6Io|&kB~)q=M%<PgQ_(!os~b4bU*+(6Xpw%*3DE*XOjpUdl>{P8pafAc8`S6z<49G|BRMt&V$ciP7%ZuIy<9UQ~?c!T$w&Hqc}`qyhX1M8==>%vHN>)31#NJTSFIqzLr{sX?(`ADA--_;E0sCn(@CJD}<q4=_BHqZhUuc6A@8z9WoF(&1uXb--lySUP!4zY8eo!XIj+o4hSD-P5yW7b)zc$3y18fBFSrgN1;N)ePTmj!vuzz#b2I61G0&A&z)x!lC3I4Qah*Rx$5h(yW<Nfd8ml?Pa^-?Q4hVh7HZ1&eR=`M!}61p3mYt9y)@XQzd$x3$>uN+@rlTW2)zzSBM$5IA<D}CVz;dJ%#@-C)&%1zM<UkVQP>9J^b1F&gq@HY{IzG%Ie2XxG6oJp+j@aQ?9)*YVe26HNs$+#LT`$V%UTJ!vvD3amn}BW~bNlfzwkh9NYt9N6&PQG2`g_X`(Pa)dF*rYcI1KS-X%=AkBwM64fW#c$2+JvT3tvVK*$z>&IU5xqP;+O`5x;*G|7IhhWdg+<xmZC*eZh8!#%x^58a_4Gf^XHL<WRFTJkppxqWqcB1b~v^}h=;nu(MAh6eVH7Cs^2zhtS_XK3Z>F)qjw2O1xEN-H?t}>hu0pD|Nv1xNxLyAswuH*Oa&Xln#OjbQ**_SBmsnP;nf0~-n(^%`ZDJK63etoz$xN)`EFRoBY)8&1rnFQ<pv+lkY+-PHqtK}WJH~QYTXjYbY9%2JP`a?i-xHWTo+qxE=iTlI(`e42)lqL`x2D_YnnajPlU`CP0x`K`^;d0K&b@<DHzWd^!MV<HW6<^;y?&~1h6c_V7EyK9b-Q2tTw5{!j>YM*zcCRtB%Xaa2l8lGy(RQ`=E6Pb$ngO|Yd;6?TZ#bem`{mC)`B39MUc9|*JH<6%OjGKAqBss8AX6uF&Z5s*kclL3rd+}EQuBGm|E}8X_)E<@eyZ#kBVaI&Lt)>!&S+HOMh$Q5H8pU0A2FQ=HyHqW+sv1MtxU_nv1@aB$+}<lKZQQ5k!g|k{ZPp!P0G<qC^;%c9c`yCMzh(oMnkpXfdh(kw5&?m80}ZIKz~{Ck=ocTaJh9^#J4YjYN4>T-ufSl#J*#1LCX_&fp{Jj{JAf1cJ+GnN5@V!Nc4j$^iLg7Gd$|#e(utVf>@V?mbAvLDdgO6-E2JH(|wTi^YYmE_nYmZlX`Tv0MAg8VaU@^80vBgLuOqVI)-+Jf`k77P)h>@6aWAK2mtw}m|ZiuA^nOZ003BP000dD003}kZ*FB@Y;SLCE^v9Zed}`DR+jF6J;fe&bu|#vH1DF6C{<3!>Grfc_OUf5HKS4~APJFZkpLS2O))9YkMjg^Y#+xbj=Ph|X<uGo{-2l7|MMiXzP0uSHb78TdS+B6iOasMz3yx6i)*#oy=9sxPc4?iSuj$IX_Q7P2<giURWJ`yFAbtlMW-k;jY3}~quBRDdOcPn)J><piv0;nrBg5EdvCG$O`;n+4Z^V>t5vj|jnx#@=phQtqp?40?Cg9oUGH19__0cSKhe!5=sotmneIAKj;BUmJXWh9ovJumQU?S~6o-DC)B$MVk9^b$2)>cGz!2~}nFS9C6ncT~LjOGFcJONG(Q~{+m07f+tA!V*Ze0zR=}r{R)~dC8W~!#K7lc7LAq;sF0@RBMFU!%?K>Q(>is&m=-DdNQ3#_Km%on624RweDgpnM_4!3%eq|31%rj1kY%s-J4yD9*UCb7R(r?EHp^~edC(Ok{^G{wMo#<8~|QibXd-efY9LeVlMQmxhR{bB5{)M-R5bKl7_X3Wtj5=C$V9~l4GU-(2Lrly9Lh%)nr{wyIf5zb_|y7N^Oj|u03&tNhgM$1?V$mlan$++t~i4Z^ay%D`9axasV2pdriJST1mk|~i>vs4KwpFU9Ih!7s6E^&^czxnJ&<DnluyzyWZ2a7bhu~^fnLp*1GJ()$(S!1yl08YjM(RrCR{<N5&w)z#}bwo(<Mg+yw_fv2uswgkrsnu#b!F&<LshZ59p}7tsa}_1#O3-2Ml6A7Pa~czV?%lql^uycWmAd?VN~F@4pHc5SJHNkm|CTzS1{(`6oi+%}km&4~dvBQF*Eu;k4QBqyiR)4gD(}=To?kq<c&jd6T|B<{+r>}n;_1bUi)R-<sEfDs?B&H%b@9{1n~TTl;x)bazlzE~qx*kDjdvH{)6HK{;@QQwDEj*1C0?M7H;QUMri*uY@*Q11R~J9hGhO2ab@vSIzTul^7k{M>mHmcp{txOtrPg1d>^pivPo7ZgT!LRHYLcrz=H6cd;_tYfm#F-=i=U+<fJ?x>z<XT(OyhbAh~CoWb6mcl;!jM0cMQl=bowJf_Kf;`r)tb8O4S%RG)#m0EA{)5Zn@$+`gtuKpl|Nrdn)pyDe&!Y=$Gz+0&d{qJH^<0i?$xq{R?WGhsOkw%Qy7wEe8CG0cL7ErB?u#N%fc^d;_dKM;oBpU!})4{PG<-WDMw^r$i`S`4!b+I?>m~6Q#R&20A@wXn(*cF%Uw8Vp_gt(4PrSpD}|FOE9u6EInr2eJ2EX%B8-+XulE4e^33qK#SiH-d-7s{S3erQ}C6++FPdWJL%ztT>ivEeryW7V3PeCNboHf!Y~nV^9~K7{1brjw~KFucbG+A5E6e<%yd7Z`fDM(1s#Kp76i9Em~S<y7&C9>LfU!?ARnX2w<03K{(r%^pUW7(p<<A%98oWX#nA2(Df61p_7@a=BTWCAT4nM+Gl2g{Fg_7k`&k&3n+8H2E8XH-=FA_2jz0@KKD+qeOu(mtwKqzLgr6sLL63i?pVxvg#>Mvx)Effsr7*{Hynf9%W*+}53-NP9=bzD(2=FU;_KI#^;o=Q7_88!ZQeo-+o{|5ORmTf7_Z@QqD&`n^#dRK|)t`A#K*$Rj(Gw;G>k8<i=Pb#ZEnZ5U=Q7SrXun}<F<+qmQ$xYOac!31SHdsfOB13IUMf~#KM9VWYmsIdVRS+@{v^Vwx#Jsp{X@-dB#T*)I_}P`&sp2TL=AniSRonHWI3P1V#a<#7HRBz3E9_JO(QbU(`W@tGAARh=*61s*(g}}<XWkD5H3@)VQI8bt)^Pcyb;|!43Z#)xqL|8&tyr>DR1t51=Bf%t)$+<gv^sTRY@9+&eX~u!+w)jMOH0I*JSfE%%{sViUV?*0K#%1HjOObDfL2L%-ADW!b_&Gu`Ay{qv|oNU$ThN;)+~A8rmqD&HNF2Cy7U`pHdkzlfhzvLS*`>Oh_Y*{f7Y|WEl>lbG&(&khc>M&~O;ZcNwyaLj9fwBf#{Kh8N|qk`F+>C!8~Nx}43FzX%fY0?7&V5;!8{0?erTl>CbseaHiuMBa>i2QQ^Q$Yr1=M>IxqD(1lF8h#uGz)%sXfNYGId?4?Py%C~W0FQ#kwI+Y%6yU9Wj~o(ij@&)=i3l6yNseP8RR-;f=u1?j&si`|2pw=phTa5-Av6Cc-y;`w=1(T<T20pMB%Q$#Bix7Jm31^BuVYHx_~8U&4#`6!XPSD7CghS5dwJ=Sx<6%4lo}x~6@8M!mXbR}?ijJvC`i{T1U?85LIf2c6k>E4sBuIt$e4yY3E8iXsmStt8Pn*Z6khhiBbJTE<S~Es6`X1`OH}gV(kH36B)5irWaWboVu=ulrZaM?2`3}+QDP5{JCT^iOAa_Ol23PQuqgGD#!C{0KyJvPhQH@8=R~>%&_WJy2J9kAKm{5>N^TJWkj9Z3&AbH6k&qKb3^)!5Q8AHAtq6NGG;$m*DSdGFpYH$m)&myRd&~il)mtga-)AIcL&(7GkOnp(FIxR`v^-o6ef24E#XLy^659vUB|FnBUS9-fB(mecQ#VNxi4ni>W^;_e|ActyGm?cxaHjq#q~1xA)II;4d}MWV=FQhCc)(5EhlHl;FgQD;uK!4l(b)edq0;xiT4zI-@qZFiBoKzd$Wx#A6etnn{f}it=)Dt!Xa4whs1Ch&LNfX<UhG+e{`BVkKhTJe9H-N&t4@bLyA-!L?M}O{+MO=G_(5y1S68jQ4!#C>V3o(M)9TSH{&4*+y*6K5f452R^cO$K%X58tgMU)FhkEkGW&5b7zwp2mcIz1y2!a8<=Z}nF0N~|I8bNRRi$_3B$VVXP(sh@H-R*C|0Qw(vfdK}hM+JIx+Z#yzHp&8Mso&<VoA{DJ?DjGEJ#K{i?*n`Eq58)=cW(dg_lH7?b`P!SFK!F1@P`{}0TBJguM6b`mU0sq4U>z3+oKnIfTY>o)<CzL(Lgw&r$;A)0XXKXs)?LC(H2nA-NU=)`++Hx*1%x!pp9k-s)2tDNwbBjV9e%j1tiBiH-G!vTb~PRnI0gypcT}^I0wC~;%*Bcz6H6!p~MLS7w-2M5Y2-vkgwJ5WVKm91d0|l)ZN7gw?ca=F=!G*C!gK@{1BSv>qk2~J7fP;acGt}?mpv<Vn>H!*yYTN>uN}mzRSV4;zE)snUbwHfw>9dIj?fZO9KS*e$qe)isph-RpY8PGPo(+2mxR}BNBy-2@r%xvW`HKg5n^K!Um}fr*`M=-9Jc;TAg5X>shGzrzi*=sZ?t;ZjdfdZV(W06pXJYq~Lr!x{<`A8*?%}H%O!2z(8t*1Jm^>5(z+sX>;f$KF6;McV8{oD;fi4hLMIc=0^)WLSWs%ms0>}OwfGLNYm4r>psdlBJYbv$lV=<$J|JWMx0tOoS%?^I6q0q`kqV~sV5r$+zho>S!T{U`O+eZKMz1b0SEANrwm4p1Tw$dV1psr0EQoydgo_X>kf~J5s*cS`N|LXZF8c?X-deTt;wj)Z=I8+sO9+($+ubjh=k2NAWIugYHrqyFwBu=ykk(fHuY=!)GI;jhjitKLLIW!%Q!68(2{|UoS7F+>f~#}VX2cn|H{uLMV_i=qtT{LGO-ctP+^S`BMhftbR%v@Xjt%a=C5J;r6+Q;9n%~6S<Y$Vs_P1BVeXwfB-Mm%hrw`NBVuS^i+JggQ3>E7%iJ{J;H2w?PwnI7QS11)j&_dP$8H5?P+wzZF^x$~oEX4{1S3J6V<apk*aFGNiOWql;$G9EHPcQ~e~u`VeZ{FKPRwHbZl*<6tRbk!#%LOmXG?OAVWVqxaG*e3^7M#pZhh`D2cMuXf@I=5p%!>5j|K!h$5kH@+1kAvQLCgu3d0Y_4uuqs)z?wG$>y~Q69m)8KlHl`eM}1d*rLQn7p+1U7)I?^HFZs`7|s>rBsngOh8R>vbF`v@C~g-uJ=ufLyU<jtkxpcNv_jF<QS-PFB;#NL$4lB?9qsR5Zyo1N$4H|l{@7V1dN_bKZzw6SMbb!vbmlv5<)FLLN75L13vv!;#I5A;3HywYu66<vk5yew>!_Tw&!NfPBCJ3lx>DyTL?J2^JjEFe^#w;b;F4tOEl3HB1M>W1Dot_ga)i?4u9H))y1idZHXX4X8uV7)`a_-hPg2QF4`<6b_Qz01<PSq(1+y9HlbrboOu_`DuPxHIa<w$-`>96QsV=rsH&ifhtb%bmMP<I5vP@@;LWMq1Q<vU3rYJqg%F*>HK7!Al#Y7Wy!jyeaCx(Rd7*QjUzyWaN8*l>M?sj4ZWWUS+p|`G1`ZhkfedqS)w{G6gyBHO_AZMe$Svq?SWNyB`jESTu1;bA5{_j2^b7R`DMbviTZEt?V70vzbW7ir3S#Yv9P6Cf_Md~&Y)DU@YC?c{m<!2hZ{LrecMPkGch6LRZ`~v!%3Smz9&3Rox%>(RZ7?9k}9cUl|wXxfC3C|!vvq8{hl(|mL>5=ADTGcf)xv0vtAgLB@Dv=K_@BF|4bYgsRraC9}!vN^VQ*D;kcs_;J6Oq<aS&kOyT%7;tC1*0{lgy)te)MElCR=l3lZ3!`Eb@Y4G7c~pNg043<GRu`nc8Fk|EP~uYrnvj<(9jIGHQW;T(C%1I-A^R;L91g4WE?2g3O#|r-4)*=&H~W2N{H>zfp$ixX#74$;@2y+eovkTk(o4H2HFih+vRrKD%@K-pQR?pB<juN4y4h2CK%usQ%&IdncdVJv_YoM=dH~viM5%@83PVd3fuDVo|GWySiq$x$zU0sWbAzhaTJjQuo4PhCAeq?hLOT(D>XHjk<=$F>IAHq{V}=n-N{~#OLHB8ipkO?ZXv6rvaX~xL*R|ROnV0@1l;>VRYsnG;@Bvixg3S++T<^8`W<#P#?B~*?1hKND-3H3~MusY%?(>zm60x0wMB&{qq!AvUCci0!Q+Ibos{w4I%8jY4IsFeL%WJvLa+|b5g*_lLJU4pb*<dH<?p{1wEgcYN~M5+CLTqu~Gm`UbuE@7vI#>N5rW3s$IMj&te4gpJ>0J&<Z>RfoDY>Y#9~5mv@fC<6GrDbDJQ;+7%jb9W6jY4I#q`llVYxvWHwO)97ecUTl&)7)2a?of~S8q8V#W@@j){e86QhLf<5XghX7lOqt%vdQOfy@Zdom!fRj#NcI(yZ*wm`BVPBtnAiq9K+Om7Xhwi~aU4NoMa#s`c;T$h2t&v4D{M<uLt6-%xHVj$J^Uhpjb92u$6O$q`}jp-xOSWyX!iffs<c{G0KlFgH*H1M4VHr=2YS5GZj<gxgb?y%cd+#d-6Yx5UjDGL3+0)=${H<H$h$h$lxAWGg;xT!Kg+-tOl*VO?tQP&dDDK?Z5Q6PtdTTYMW8#EytA9^6yEgP6}1W?i9abjs4A=9?Og)(=2)+UK<1zve~{@Q4}dyuQFDxQ+lEe^MsvWU1(<=m0i3u2PNUteF4Y_8As9F}z+=X?$y?|j-RG^D8$p$g#yx{7Ewh)SgoUVzr3_JeHsZ6fWDoU&L7`Z~hG(O!Zt`j@582+v@ddu_ZDo+=U^`#E50nb^U=x1pp!bU446gR7`(DH(zKx7UG+R$domYU?+74O~8<!!&*bGFXq+AncG1aDGshxw|Qhb4or^KG*85Y(TVa=64JKa}e63rqjo+PX*j*k;whm}TQB8#=gliWy*jjwAw)!hFCJcxE~BH_81HsDlp9Z3<L@k9}l9#wHuPaASStm)Xnyw0r!CqLTzSVtstnlgl3g-{Qi{X#2sg}D@9ep!qxPitSB=0(*sIY<9!zx23IE>^QWew5D}r7MW|R+mB??d4^|ga0Xou5Wd>uB#R}WNERM_9;(df0PnzGbkbPV!KTg70r_(@gjBQWs6@DTzz>~@Jo;zvR&}Z7otY`c^hnYmKAPLdD_5M790rom{816ve*x7mM`{GPBM*RI3=-9xN)}`0yqwPGLQ|EpjCkm2m)90CSM<Kj2A7ndT7dlzZW2jVOn-AOk`{%e2YnxUXhJL9T6M%s3oP2w+<pKfo@!VwzA7Q^M$zv_zqhvC*+YZRb6>$r!kA{s^?KSvB^=xMjj!~vn&>!`XW%nU}6?;%KB55uzWm{1}LJXkZ$bi9L3<+)f`hy05q+fK`ydzTMsI-DBBQO!nz<Hxy&MdA?Mps)smSoMpdC21U#KyCgG>7)o2K<MyFS(i*ay#nXZr@YZqP;wrQkA7`KbIQ4$;!WRh(j;eJ{c>H@88iOhS_;$0oo*t5$TTG3dAeAVVWYxM&#LLbShQk>K*G;Ku&ZIQw)5ma#`gn$F3wZ6s2yP|Kj;Zk~SG{-{@*125QOR1T!EsG#3y)(!KkyS*s8s8PjOA4BKR3bKTsvj<~P$Na$l*LOXPBMWMyL!h*`$f*g1UaE?zck<jg?uM;DiJ@R%iSUX%wpwGa#Q|ISh<BWsO@&nW9%H4O=Sxc&wK8pnqi-UwQcpZ<X>hW$Y}zdB$CBinZ!)D=rr3-c|^vfncudiRrLT1VQV=`<*3w9!Oo>t+U$}}sk3D$s35%{7)_cr!F>Jv;s<J8CM)XNCz<-%C($OSdM>Eg{O7m6Kzk3o83)zZd(B_t_qY5WS2sW9Alsrt8_Ol6hmvl4Pcr0Eog|8lzS>&tw3@lVXnJ&wyRmC&reC5zj*0DL?ZFo1l|j+kwOOLlJIPmo7{^)Gs#$Kcommlway5+-pO>h|(M+$b7v>c0u}_9^OuVBW`T@lQXpz%Y$yu<-edc62G=4PuJjm5>B97PM2XiD~R2;2fXmzCzk#XUT54`A+j4`(@Z!Lq&YZ(~osh9BVX_AtL@y88yxQdK3zfAo2H`vjErSQC?gW}*%{Sl@E`!fCP^E5Yaqu@;rdND*8={*wu*z7%-dSf&?|4)Sg;FM{Q(#S_hr|Q|DrOY&tz1Uy|vkC}`ujoi%{Rs(Ydy9wB9AuLWtGd>k16Q^$fD52<U<DJc3-@guz$zT_xbO&vwW0!mn*TE|GPsV(Ep*m)D{Z=M%db%#j_O8hVqBPzJU#Je`f8FR;btYSnG!~eGS+fw$n+=Jqb|E@9Of<ARU>OF18k*PV4Y~ROq4SZ;y8-^lHSKG#`RWl)Ko?5p;k!%?dbM82Q&mE@LU|2gtD6jt`!U5wqGcb`Rk<t+l2Xt1FgZYfOLmDpqg{_v1-bgh-?E3*JWzp?PiVs6{xdy9=#(@i6y7|yh>N(8p+Z1P-cZoq3l`7E3V2zVXm$%6B;}knP#F#*Yu-n`K(VK1+_Yol0LH?nhn|GMQbK!#iPvYbn-m5Nr_mlT#O`d+b!Bw-C4<?LJ}EbXoL@x2$fK{#PM61(cpkYQBQVh!kX!_>JryBOYoz%DUpYdxgjaL)iQImv%!9XXFVZU!oF<|*-0jcDq9%XYi5fw{?lYGb+jvsAG7v1ao;bwPR3OdO?Z6CViAk16K}zj$Yq_~+GTCIYx&(705l}3X29q$3qTK5mc6!77AjDeokc5lm9G~@f>nt0>C;FDT?tM(F<~sT*=0y}`9rnj?UMlq4=|Ik!TyG|&Q`O~(~qn?%+_r7MyTE|N36!#g?Hlw2>Ai&ipSa9t8-W6pBoogdtut9Zg+gmw2TQmj3X>@iR}T4D_U%YT~@f2$F>5ha1XTyC_uLKog}*0!eJ=pb<g;0g#eb<66+6^3tNDdawVna3`*>9zn$kn@`ObzbBr^*+3vS==%sZwj5d>R2oq5Rovx1EP2rz2TtdgWfl;rz>6$3lXckGr=`SeeOB$S0J02FcuosN}=kBHL7d`Jzp7ztO_vVw$9D-ha(&AOwJzey8Q%6++M;E&}TToanH<d-N*+s9Zy<!|$gj7%M^8Vg~Qf3GGw9{`ki_^P?a|Dh~SGQjK`qBQ^oZ=<bl3mvt&{<yUd@v3k&Z99WAQ@op(&fxXU75H1ke|7gF>$+TkHvCssv}MgjZOGakWGm`w~1$+&GEJrW~-E|L$VU<=-WD1cg1X5`xoZf?3Cn2o^7pTfUT)EW)FisA)V7|wM|Z%r}LI2$H0;sI~PY+{Vbv8tT?0QYI|Z{(50Q+t8kol%b6&nne47M+HYG6IkejO%p;#>I~Vk?Xht|$bR{#=+mb<fulXp??q_)uy(&@?#-&9oRF>4SH!ICf)n$`9JZWA<Q(QkOd)>wSI*}X?;3`ia8Nf?y*J>QCu!co_NnLzt7ECtOeRjlniHoeU<o!^KEMPsM1_%)B=&!32u&g(e6%PSGt+IRx*~igThHkDn0Ov;$_SNy#G+NZy30X0|LJ~rj#_jW5)<hS>!0AleTY|sR&Y9be&onGn$jY0*4k)B*60N&h&+&2=F?FRiEmCe^6_Yxavu@IeS;6wM7}V-miNcagB3Ne13%hJu@(&nn=9TTrqg|ZO$dy?$n~%vlD=r`1=!SsobObt!$a?!)F?$9r*D)G<veC3&EQS`X6s%1mVUnCe(2(LBW{*51oEeRYQA`_4kBnlngD4T7qP*M7)ntvbHA1N%*|9{{EZ3=bQAkivmq%Hdb=OrqYtcbc;bm;3?uy*mvAGi?Z}qpcXad#Mw<>f>d|EXH_si$sY!+$5>j<te%{HiH%lB~3)*eIc1xu>E#G8-Q|ND1Uk%K1>=g}W(1<q|+?ro)5SiI}#p08m;S+%AS6?ds6+L-;^f@CJB$rm#*&CUB1KsBbDmtz`#tW-Niv4bRv;oBmKt>!jSY&HKIWf4>mbd+SWh`#~?8C+{Zu(zSzu&3l&>A^4KmrY9`eQBv|H#haYM3oh53T*k$;N3pKR6WCFL(IAdU03qArEm*O4QpM<_g-PnXB5rK&Otu?l1<EXWn$)#Iyf!{j9M#RbuOkjk+WMdku%JgRwiWH+qkyK>q3u;*nKG4eYmlNgjJNGRL=_5v*mJSIuEVIBbjSp&(2hh?y~8^%jCHr9=1y}xPo%os>YkyqM=IVQc{DxE$+9hD9#=57Du$k+LuipkHEotMlKh)IR=fRWo)6tQ8;f4Z<-m;a>n$%h{=*L5WxTczuuK(u!k%R8JI>{Hk)QeRAEXJ3os1EY%u}$@NwF$EVsi;0=C<wy?&+KvUmLpOws0gkpCWDL09eVypl0)xBXwoxP6We-p9G`a{xpa@7PauNH_H2%!rK{mT4iFv*%3t7`H4bTD8clj%iH~YtRwbWd)Xt1#UxYSz#%GzBW;!*+c=TvwS+ibJWz{UbvA2;<$LHf>UfS&`7G?3zAX+CoFr2-a~7mnY-7i1oO-oG(dxCe%N%4MPA*&8$=juj6dxGSolk)%lR<$f|+1x5l7f%s}{kC&m+;(db5bnkTE9#vIbW{ia2|QBPzx?|3jbXC$qrmG>FHENo<$T^;?q0!4xo#aEVB%Hr3+XS|N%_9o~l+$p$b?{i=U$?KQEXKbu5$8|tR?gZ+rIA=aZlmNCxW!N%Efc7P!7yhk(pbU8cK>vF#GdBXW0@7?+x83@?~NgWelW^ZFU^|19;ujG-VP%whonhz|@c!wLUSVX25XkjXir#ZPCE8I5Epay(`h@3nFe#N~^wfDNs>nq+#!9$Q46EcxV6P&3JO8kc77g}AYW8q6KzQ8iFeAg(vK3%c6d`<6*tIG^btI^T!L%xfQy+Xjhn40Z!2gtf<o&^%OW*N>(eKuKXb$J(XixbaUie~<4n&oNIXo3B8B-KcTJ7vHNQ#&#XUY?4Fb#Jst+n4t>ceP<JZFJLnB#~+bBqVIv_^xR+CbNq;2j`lFiEA28WM79GY2(dx38O6A#?61MClM0f=fVwTkM`x5!dZ}{asngrOgN_!OUbU5n8QI98x}~COk49p{Zd-U{7GI7WN6j}c(D^_t~DAveBQ(#7bi`ZJz)3vtU8xz@_2%1c1k$2!%oRr(K2-_<6yuQfJOBjdb7U4hP==a2ZJDJGzzp_4^P|2^}-khW)8FfN?r3UGi;pESTt?5WOVn<<R7n{FuGRjN>IJdmWz~(-cFb6&^(mHsY?eI8y4p~iS=0k`bEES&1*-1*z4SaK{Br0ics>hDAJI(o&#ZmN<qmwLkO>t)YAMhA0NP+Ux^)SD%UVXGvgcsuPuGOO|EE5_R}pmiB0Y9pSiicJdBrl797es?|g{evr*%db?PU#?^??rMva85i8G`=U^%GeKQFymkgg8~rERUEU802_IzzWX)}BzAil)i;y>}>zy}{FGBhLL7wuFufJJ1Jalldrf7Ea9ubn9Kd5x#Q&`OeOR!~3`IJ*caDcW(akt@{K+levYy%{I^|I?G)Lq4<I0RvkC+WibDePZ=-=xNe*r{Gs|%TKE#@o$?{EayBe;B(J*k;45TqMMDXIS|aA`D(GVkJS@)*7R1?mxb5+rc>(~~SbB**v;arP3AC-juZ?IiRKLlO8K!p4lCyjgK3jW+<9O7HS}Zyp#^jIW;1bL|lrXhzT1AhF4^q|yyrD93eS|UP?3bOK&@B`F1`qy&vb@8TlG9jR^fIMpO%IzZdJTNAYAj>fR`_XAGs_<BQ5-EY&$#Fm7n#=VZm+~n&PODK#k2+=Y<Ag<1)sOIeb%b8ah%5`POuOWODt^|l01N`t0QVsdqpH0$F6a#mMk(oUa2K59GK12L<jq6+dS>P$KBg)7u>xM_2JB?{)*!jFU(KSRui9Gf$YSWR&$`MGJDIgR(k9I*R6dtO(WVbuuBKWCv<oLV`pErJN-vT0QopiaLY0pdr_4=ds|n8lYuyJY-sv8(&acCdbYXzNKahKd)LY(#ojnrCZ)WVl<rE~eZAsofH>zkPZE2voSdP#H9yVcl1c46-x`;@Z1no(FbP;pK+C5~kRy!q&WLvS+T9&g4lk>1e*69Y?nZ0c#T`vGT}D_{gQ;f{<+?tNqK7@vMt*<A2a2A0T0xTX)9N+mbF^{7<~j<;)}A^i^e0}5BQ+1?Jog|q>#WAUIR(h_nTf#czd2`WzZkg`wu^xeu9a80a>UT;fFz?;zPN6nS1fLL=gomGT5`qP`iLPI_0j<!b=`CODnORN<JGyF(6zUL*X5$ZKC*!8?*OG;4a<N#XjcFO<45EEC|l@xIb0jjkw7YkT8(`qBkK8G>o|{A^c9uYl9$d@MXb7eNmOJk(Fn;|?cST1D0>ILUfeTumBpg(i-<~L>S%?gtN?T?&c%JnMSF8`eeQgoW##oM%e-3kX4Z6;^^Re5j<NJt24qeqC?8j4yn6nx3gn0+IS~P&TeQl3_sSf&4y-!j;_`(?G$XxZTwg{r_D$Bc3bhhaFj{8Cti&$Wr+3+>K<GiD@sA}poDGEkUx3qmOx}=ib?Mwir^oKi)~Tt>;t3}Fsu)5DDj<H><sFasvN_|ll7CT`_g;4N&X*!{n!mMC&w5cwiDAL*O#zaA(k$pHE;LDJ`7)EVG>Kr&OG<NRN;jx2Eo{O%Z`)-L-VtP&<U_uHx1#ip-3>U}$uQ~WC&OeyCiu)#6QolN7wp(rv6k6Ldl_%$e3^TYm!V`-a8Ths%G$WCp6ZsV&cB<d@-8>|shX!QmDys07FtGmh}z$f)@^GRU?9)y63ie}H)<glf&78t45K1sS+e%v@!l<{B=`*M3k0c6fy|+S;BvnomygT=18iESJ+Wzpl5&>MdMhpQSMY&~)^e9Ut&+^VhX=0A2UEia`aGoy(r+jKRu(wVcF2xa`4qvGXkA3{H7px1dRkpsmY;jRm0L10pQ5>23?GZQl?Y!p`dC!s$rhexvBSTODVL%prPf-P_QfgL?Oipi+sDS2JP$(sblTQ|Pur6v_$wYG_FtDRLEBbbOCX+{;H2A=6P_15Il&>hCntJtFqUO}OrFMlp%VLK>!jhulZRxXU2{B@d4|)i^nMmIXT(Re3Q`jf=b$@Dgq=Iimcw(i=8@B?eSrV$rpBY`=oW)HpP*?aq!#6bRDMD)cQ20lgE~)cwK3T%{-OMzIaN0H0oL=>6@GZt_MRBGY#}|`Kf_UE#SO{?nw5EcNKF^BPxk4hD7%@?w~YA1MmC}45J1-vrt*&^ay$ZUARpq~!ZY=26@pi3v~+XhhQ2fVRJc6n{4zWvDV$~f2JX&(08mQ-0u%rg000080C|O&T?I0Qy>3JR0PNHN01yBG00000000000Jebu0001Va$#w1UvqSIWMyu2E^v8JO928D02BZK00;mnzL#BlYWQr|8vp=xSO5SD00000000000002Cft*AD0AyiwVRL14E^v8JO928D02BZK00;mnzL#C}*qwwL1^@tU4*&oO00000000000002Cftz3e0BmJ;Wo&aUaCuNm0Rj{N6aWAK2mt4PgIyaS3*>?c003GS000aC0000000000006du+-3j(Wq5EfUuAY-Y%XwlP)h*<6aW+e000O8`KFj%Gr1xCiX;F4SZe?P4FCWD0000000000wt<Ln003}kZ*FB@Y;SLCE^v8JO9ci10000500jUd0RR9!l>h($00'
os.environ.update(OUTPUTS="zones", LETTERBOX="stretch", TOKENIZERS_PARALLELISM="false")
T0 = time.time()
BASE = "https://storage.googleapis.com/openimages/v7/"
BOXES = "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv"
ROOT, OUT = os.environ.get("HP_ROOT", "/kaggle/input"), os.environ.get("HP_OUT", "/kaggle/working")
ANNOT, TMP = os.environ.get("HP_ANNOT", ""), os.environ.get("HP_TMP", "/tmp")  # a test on the PC: small annotation files instead of the downloads
SIXTH = 1 / 6
MAX_MIN = 240
CAND = dict(tiny=20000, empty=15000, women=50000, heads=9000, arms=6000, men=45000)  # scored by the phone model, in this order
TEACH = dict(men=5000, tiny=2500, women=2500, empty=1200, heads=2500, arms=1500)     # of them, scored by the teacher
LOOK = dict(men=1200, tiny=1200, women=800, empty=150, heads=500, arms=300)          # of them, for a labeler
WOMEN = {"woman", "lady", "girl", "bride", "female person", "fashion model", "model", "supermodel", "beauty", "blond", "bikini", "lingerie", "brassiere", "dress", "gown", "skirt",
         "miniskirt", "long hair", "bridesmaid", "princess", "ballet dancer", "photo shoot"}
PLACES = {"beach", "swimming pool", "water park", "sunbathing", "sun tanning", "swimming", "shore", "coast", "leisure centre", "water slide", "crowd", "resort", "lido", "surfing",
          "spring break", "summer", "vacation", "bathing", "seaside resort", "beach volleyball", "beach soccer", "festival", "audience"}
SEA = {"beach", "swimming pool", "shore", "coast", "water park", "seaside resort", "sea", "ocean", "bay", "resort", "resort town", "leisure centre"}
CHILD = {"girl", "boy", "child", "baby", "toddler", "infant", "kid", "schoolchild", "teenager"}


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


for mod in ("timm", "transformers"):
    if subprocess.run([sys.executable, "-c", f"import {mod}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", mod])
zipfile.ZipFile(io.BytesIO(base64.b85decode(CODE))).extractall(f"{TMP}/app")
sys.path.insert(0, f"{TMP}/app")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import train_student as ts  # noqa: E402

torch.set_num_threads(os.cpu_count())


def one(name):
    hits = [f for f in glob.glob(f"{ROOT}/**/{os.path.basename(name)}", recursive=True) if f.replace("\\", "/").endswith("/" + name)]
    if not hits:
        raise SystemExit(f"missing {name}")
    return hits[0]


def lines(url):
    if ANNOT:
        with open(f"{ANNOT}/{os.path.basename(url)}", encoding="utf-8") as f:
            next(f)
            yield from f
        return
    for _ in range(4):  # read once from start to end; a broken connection starts it again
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                f = io.TextIOWrapper(r, encoding="utf-8")
                next(f)
                yield from f
            return
        except (OSError, urllib.error.URLError) as e:
            say("reading again:", type(e).__name__)
            time.sleep(10)
    raise SystemExit(f"cannot read {url}")


# 1. the Open Images photos of the packs
where, packs = {}, f"{TMP}/packs"
os.makedirs(packs, exist_ok=True)
bins = [f for p in ("base", "oi6") for f in glob.glob(f"{os.path.dirname(one(f'rows_{p}.json'))}/{p}_*.bin")]
with ThreadPoolExecutor(8) as ex:
    list(ex.map(lambda f: shutil.copyfile(f, f"{packs}/{os.path.basename(f)}"), bins))
say(len(bins), f"files, {sum(os.path.getsize(f) for f in bins) / 1e9:.1f} GB copied")
for p in ("base", "oi6"):
    f = one(f"rows_{p}.json")
    for r in json.load(open(f)):
        m = re.search(r"/oi/([0-9a-f]{16})\.jpg$", r["path"])
        if m:
            where.setdefault(m.group(1), (f"{packs}/{r['img'][0]}", r["img"][1], r["img"][2], r["path"], r["img"][0]))
say(len(where), "Open Images photos in the packs")
if len(where) < 300000 and not ANNOT:
    raise SystemExit("too few photos: did the paths change?")

# 2. what the annotations say about them
for _ in range(5):
    try:
        if not os.path.exists(f"{TMP}/desc.csv"):
            open(f"{TMP}/desc.csv", "wb").write(urllib.request.urlopen(BASE + "oidv7-class-descriptions.csv", timeout=60).read())
        break
    except (OSError, urllib.error.URLError) as e:
        say("reading again:", type(e).__name__)
        time.sleep(10)
desc = {mid: name.lower() for mid, name in csv.reader(open(f"{TMP}/desc.csv", encoding="utf-8"))}
mids = lambda names: {m for m, n in desc.items() if n in names}  # noqa: E731
m_women, m_places, m_child, m_sea = mids(WOMEN), mids(PLACES), mids(CHILD), mids(SEA)
m_anyone = mids({"person", "woman", "man", "girl", "boy", "human body", "human face", "human head", "people", "crowd", "swimwear", "bikini", "clothing", "sun tanning", "human leg", "human arm"})
b_head, b_part = mids({"human head", "human face"}), mids({"human arm", "human hand", "human foot"})
b_woman, b_man, b_person = mids({"woman", "girl"}), mids({"man"}), mids({"person", "woman", "man", "girl", "boy", "human body"})
say("labels: women", len(m_women), "places", len(m_places), "| not in Open Images:", sorted(x for x in WOMEN | PLACES if x not in set(desc.values())))
child, woman_said, place, sea, anyone = set(), set(), set(), set(), set()
for line in lines(BASE + "oidv7-train-annotations-human-imagelabels.csv"):
    iid, _, mid, conf = line.rstrip("\n").split(",")
    if conf == "1" and iid in where:
        if mid in m_child:
            child.add(iid)
        if mid in m_women:
            woman_said.add(iid)
        if mid in m_places:
            place.add(iid)
        if mid in m_sea:
            sea.add(iid)
        if mid in m_anyone:
            anyone.add(iid)
say("human labels: a woman", len(woman_said), "places", len(place), "child", len(child))
tall, group = defaultdict(lambda: [0.0, 0.0, 0.0, 0]), set()  # tallest woman, man, person; number of person boxes
people, heads, parts = defaultdict(list), defaultdict(list), defaultdict(list)  # boxes x0, y0, x1, y1
for line in lines(BOXES):
    v = line.rstrip("\n").split(",")
    iid, mid = v[0], v[2]
    if iid not in where:
        continue
    if mid in m_child:
        child.add(iid)
    xy = (float(v[4]), float(v[6]), float(v[5]), float(v[7]))
    if mid in b_head:
        heads[iid].append(xy)
    elif mid in b_part:
        parts[iid].append(xy)
    if mid in b_person:
        people[iid].append(xy + (mid in b_woman,))
        h, t = float(v[7]) - float(v[6]), tall[iid]
        if v[10] == "1":  # a box around a group says nothing about the size of a person
            group.add(iid)
            if mid in b_woman:
                woman_said.add(iid)
            continue
        t[2], t[3] = max(t[2], h), t[3] + 1
        if mid in b_woman:
            t[0] = max(t[0], h)
        elif mid in b_man:
            t[1] = max(t[1], h)
say("photos with a box of a person", len(tall), "of a group", len(group))
m_all = m_women | m_places | m_child | m_sea | m_anyone
for line in lines(BASE + "oidv7-train-annotations-machine-imagelabels.csv"):
    iid, _, mid, conf = line.rstrip("\n").split(",")
    if iid in where and mid in m_all:
        c = float(conf)
        if mid in m_sea and c >= 0.7:
            sea.add(iid)
        if mid in m_anyone and c >= 0.3:
            anyone.add(iid)
        if mid in m_child and c >= 0.3:
            child.add(iid)
        if mid in m_women and c >= 0.5:
            woman_said.add(iid)
        if mid in m_places and c >= 0.7:
            place.add(iid)
say("with the machine labels: a woman", len(woman_said), "places", len(place), "child", len(child))
rng = random.Random(41)
pools = dict(men=[i for i, t in tall.items() if t[1] >= SIXTH and t[0] == 0 and i not in woman_said and i not in child],
             tiny=[i for i, t in tall.items() if i in place and t[3] > 0 and 0 < t[2] < SIXTH and i not in child],
             women=[i for i, t in tall.items() if t[0] >= SIXTH and i not in child],
             empty=[i for i in sea if i not in tall and i not in anyone and i not in woman_said and i not in child])
taken = set()
for g in ("tiny", "empty", "men", "women"):
    left = sorted(i for i in pools[g] if i not in taken)
    pools[g] = rng.sample(left, min(len(left), CAND[g]))
    taken.update(pools[g])
    say(f"{g}: {len(left)} photos, {len(pools[g])} go to the phone model")

# 3. the phone model, as the app feeds it
maps, cut = {}, {}  # cut: key -> the part of the photo that is used


def picture(key):
    f, off, n = where[key[:16]][:3]
    if f not in maps:
        maps[f] = np.memmap(f, np.uint8, "r")
    im = Image.open(io.BytesIO(maps[f][off:off + n].tobytes())).convert("RGB")
    if key in cut:
        x0, y0, x1, y1 = cut[key]
        im = im.crop((round(x0 * im.width), round(y0 * im.height), max(round(x0 * im.width) + 8, round(x1 * im.width)), max(round(y0 * im.height) + 8, round(y1 * im.height))))
    return im


def overlap(a, b):
    """Share of box a that box b covers."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h) / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))


def head_cut(iid):
    """The largest head of a photo with one person in it, down to the chin; None when another body would be in the cut."""
    hs = heads.get(iid, [])
    if not hs:
        return None
    x0, y0, x1, y1 = max(hs, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    w, h = x1 - x0, y1 - y0
    if h < 0.12 or w < 0.05:
        return None
    y1 = max([y1] + [b[3] for b in hs if overlap(b, (x0, y0, x1, y1)) > 0.6])
    c = (max(0.0, x0 - rng.uniform(.1, .4) * w), max(0.0, y0 - rng.uniform(.1, .5) * h), min(1.0, x1 + rng.uniform(.1, .4) * w), min(1.0, y1 + rng.uniform(-.03, .08) * h))
    mid = ((x0 + x1) / 2, (y0 + y1) / 2)
    others = [b for b in people.get(iid, []) if not (b[0] <= mid[0] <= b[2] and b[1] <= mid[1] <= b[3])]
    return None if any(overlap(c, b) > 0.03 for b in others) else c


def part_cut(iid):
    """The largest close-up of an arm, a hand or a foot."""
    big = [b for b in parts.get(iid, []) if (b[2] - b[0]) * (b[3] - b[1]) >= 0.08 and max(b[2] - b[0], b[3] - b[1]) >= 0.3 and min(b[2] - b[0], b[3] - b[1]) >= 0.12]
    if not big:
        return None
    x0, y0, x1, y1 = max(big, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    m = rng.uniform(-.06, .04)
    return (max(0.0, x0 - m), max(0.0, y0 - m), min(1.0, x1 + m), min(1.0, y1 + m))


def score(ids, make, run, bs, limit):
    out, t = {}, time.time()
    with ThreadPoolExecutor(8) as ex, torch.inference_mode():
        for k in range(0, len(ids), bs):
            if (time.time() - T0) / 60 > limit:
                say("time limit at", k, "of", len(ids))
                break
            z = torch.sigmoid(run(torch.stack(list(ex.map(lambda i: make(picture(i)), ids[k:k + bs]))))).numpy()
            out.update({i: [round(float(v), 4) for v in row] for i, row in zip(ids[k:k + bs], z)})
            if k // bs % 100 == 5:
                say(k + bs, "of", len(ids), f"{(k + bs) / (time.time() - t):.0f} a second")
    return out


net = ts.load_net(one("f30b.pt")).eval().to(memory_format=torch.channels_last)
W, C, R, M, N, G = range(6)
phone = {}
for g in CAND:
    if g == "heads":  # of women that the phone model sees as exposed
        pools[g] = []
        for i in sorted((i for i, v in phone["women"].items() if v[G] >= .5), key=lambda i: rng.random())[:CAND[g]]:
            if c := head_cut(i):
                cut[i + "#h"] = c
                pools[g].append(i + "#h")
    elif g == "arms":
        pools[g] = []
        for i in sorted((i for i in parts if i not in child), key=lambda i: rng.random()):
            if len(pools[g]) < CAND[g] and (c := part_cut(i)):
                cut[i + "#a"] = c
                pools[g].append(i + "#a")
    phone[g] = score(pools[g], lambda im: ts.to_u8(ts.letterbox(im)), lambda x: net((x.float() / 255).to(memory_format=torch.channels_last), logits=True), 64, MAX_MIN * 0.5)
for g, s in phone.items():
    if not s:
        say(f"phone model on {g}: none")
        continue
    x = np.array(list(s.values()))
    say(f"phone model on {g}: {len(x)}; strong >= .1 {np.mean(x[:, G] >= .1):.1%}, >= .32 {np.mean(x[:, G] >= .32):.1%}; nude >= .07 {np.mean(x[:, N] >= .07):.1%}; woman >= .4 {np.mean(x[:, W] >= .4):.1%}")

# 4. the teacher on the suspicious ones
sus = dict(men=lambda s: max(s[G] / .05, s[N] / .02, s[R] / .25, s[C] / .4), tiny=lambda s: s[G] / .08, women=lambda s: (.08 <= s[G] <= .93) * (1 + rng.random()),
           empty=lambda s: max(s[G] / .05, s[N] / .02, s[W] / .2), heads=lambda s: 1 + max(s[G] / .1, s[N] / .03), arms=lambda s: 1 + max(s[G] / .1, s[N] / .03))
found = glob.glob(f"{ROOT}/**/ft_last.pt", recursive=True)
sds = [torch.load(next(f for f in found if f.replace("\\", "/").endswith((f"teacher-{n}/ft_last.pt", f"/{n}/ft_last.pt"))), map_location="cpu") for n in ("ft8", "ft10", "ft12")]
sds = [sd.get("model", sd) for sd in sds]
torch.save({k: (sum(sd[k].float() for sd in sds) / len(sds)) if sds[0][k].is_floating_point() else sds[0][k] for k in sds[0]}, f"{TMP}/merged.pt")
teacher = ts.load_teacher(f"{TMP}/merged.pt")
rows = []
for g in TEACH:
    ids = sorted((i for i, s in phone[g].items() if sus[g](s) >= 1), key=lambda i: -sus[g](phone[g][i]))
    n = len(ids)
    if g in ("men", "heads", "arms"):  # half of the budget the worst, half at random: the easy ones teach too
        top = ids[:TEACH[g] // 2]
        ids = top + rng.sample(ids[len(top):], min(TEACH[g] - len(top), len(ids) - len(top)))
    ids = ids[:TEACH[g]]
    s = score(ids, lambda im: ts.to_u8(im.resize((224, 224), Image.BICUBIC)), lambda x: teacher((x.float() / 255 - 0.5) / 0.5).float(), 32, MAX_MIN)
    for i, t in s.items():
        q, b = where[i[:16]], tall.get(i[:16], [0, 0, 0, 0])
        rows.append(dict(id=i, group=g, path=q[3], img=[q[4], q[1], q[2]], cut=[round(v, 4) for v in cut[i]] if i in cut else None, tall=[round(v, 3) for v in b[:3]], people=b[3], crowd=i[:16] in group,
                         f30b=phone[g][i][:6], teacher=t))
    if not s:
        continue
    x = np.array(list(s.values()))
    say(f"teacher on {g}: {len(x)} of {n} suspicious; strong >= .15 {np.mean(x[:, G] >= .15):.1%}, >= .37 {np.mean(x[:, G] >= .37):.1%}; nude >= .07 {np.mean(x[:, N] >= .07):.1%}; woman >= .4 {np.mean(x[:, W] >= .4):.1%}")

# 5. what somebody should look at: what the teacher would cover (or is unsure about) first
wrong = dict(men=lambda t: max(t[G] / .15, t[N] / .03, t[R] / .4, t[C] / .5), tiny=lambda t: t[G] / .12, women=lambda t: float(.15 <= t[G] <= .85),
             empty=lambda t: max(t[G] / .15, t[N] / .03, t[W] / .3), heads=lambda t: max(t[G] / .15, t[N] / .04), arms=lambda t: max(t[G] / .15, t[N] / .04))
with tarfile.open(f"{OUT}/hard_look.tar", "w") as tf:
    for g in LOOK:
        mine = [r for r in rows if r["group"] == g]
        hot = sorted((r for r in mine if wrong[g](r["teacher"]) >= 1), key=lambda r: -wrong[g](r["teacher"]))
        cold = [r for r in mine if wrong[g](r["teacher"]) < 1]
        pick = (rng.sample(hot, min(len(hot), LOOK[g])) if g == "women" else hot[:LOOK[g]]) + (rng.sample(cold, min(len(cold), 60)) if g in ("men", "heads", "arms", "empty") else [])
        for r in pick:
            r["look"] = wrong[g](r["teacher"]) >= 1 and "hot" or "sample"
            b = io.BytesIO()
            picture(r["id"]).save(b, "JPEG", quality=92)
            data = b.getvalue()
            ti = tarfile.TarInfo(f"{r['id'].replace('#', '_')}.jpg")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        say(f"{g}: {len(hot)} that the teacher gets wrong or is unsure about, {len(pick)} in hard_look.tar")
json.dump(rows, open(f"{OUT}/hard_rows.json", "w"))
say("done:", dict(Counter(r["group"] for r in rows)), "to look at:", dict(Counter((r["group"], r["look"]) for r in rows if "look" in r)))
