"""Kaggle CPU job (free, ~2 h; written by ml/kaggle_hard_people/make.py, do not edit run.py): people pictures that the teachers get wrong, out of the Open Images photos that are
already packed for the long training (ml/kaggle_long_pack), so nothing is downloaded but the annotations. The teachers' own needless covers on phone regions are mostly men in
swimwear or shirtless and crowded beaches with tiny people (RESULTS.md, 24 Dec 2026); of their ~74,000 training rows only ~1,350 are bare-chested men without a woman.

  men    a Man box of at least 1/6 of the height, and no woman or girl in any box or label: not covered at any level unless nude. The boxes miss some women, so whatever the teacher would cover is looked at
  tiny   beaches, pools, crowds where every person box is under 1/6 of the height: the guide's size bar says that skin does not count there (Haiku looks at them)
  women  women that the merged teacher is unsure about, strong .15-.85 (Haiku looks at them)
  women2 (24 Dec, after 500 labels of `women`: the teacher is unsure and only 3% are exposed at level 2; of those that it would cover at level 3 half are modest, short sleeves of the older guide): other photos,
         half of them unsure at level 2 (.3-.85), half covered at level 3 only
  empty  beaches, pools and coasts without any person box or label: all answers are no
  nobody (25 Dec) any photo without a person box or label where the phone model is suspicious: things that are covered for nothing are the user's main complaint
  men2   (25 Dec) more men: other photos than those that an earlier job scored
  heads  only the head of a woman in an exposed photo (a cut card at the edge of the screen, a round profile picture): cut at the chin by the head's box, so nothing below the neck is seen
  arms   close-ups of an arm, a hand or a foot, cut by their boxes (two of the user's reports are such pictures)
  legs   the same with legs. Guide v7 (user, 24 Dec 2026): a body part that does not tell whether it is a woman's is not covered, so somebody has to look for a clue in each of them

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

CODE = 'P)h>@6aWAK2mqU@m|f2n$70Mx008sV000mG004AyVQFq(b98lNWo~pXaCz;0dw1K$lIQ>W6d2~*djW@pNJ@4b=F+o{qa>c|INsPvc1NRwfFvj)A^`*dMadrD&#>>u**$x9_w3o%7xLHH`c-u|8V^!R?#zEHA4??AkLvE~dUaKGuh)B%hjHSRtH{Y#X%ab`bP=s5&Nt~SUPmvZ@`n>AES;0_FuUnHC{V<gn>1cH>9)+arISUuvk1$uh)Vy>)9=1Id-K|HA34iB-8k2$o_}=oA}tCoR)+ayR8E{#m@k}lIE&WKZWSfYRg&%!$1U@1QAP{rt7sD^u@or!&T6{}6DLcHxQwr(!XqdM+I$xm5x_or9bdk9{>mw%a88f^P&h@pELHRFW__$)_}Q(qj7w+m#G!`-{4vS}(u@CdktS;oBVDIE0(BR~m#fl0dX-06p3bA9h?7fa6PDCe!Lt=+*~GbuqRa`4ESi^nCkq!&j%vrVv@B`(ySQ9AvvoMX>O0?k^|>?j{ZZd}z6mceu}+fan<ICbt`{`uI4M(ZH@eBv9MixH;rY&&;Z-y!=6Mt)#VReGaC^Clk}@pgG;!hrfUILG&%K2-#+ztyL_p6%TEV!yrB-QJi<IC_sQMzxqJ&mY)|`jmrzzua+@&)Q6BJxWVV*d>@1Hx<CsM9Qi|No0&7XfACD+HV=Xso!#c_6967Jx632X|Aa=Rc9G3A3nn9o;Eu?g2}`VwX7d{sD)=_4(HSqUj0aH*qSuXhx0FbfVLOcv%vq`%M8^_u3IMqX5pvRnN*PW30Or~aIpvcGJjt!XO{lSR7G--=sPs$At!xS;hm58_R9q`xHF4Gk-#$;{0Al!jRQ;wK3gNt#dn<u+mX!!-(gdBpqV)$<pQD#+NOkmQRz+^LUW#_KZ5^_Mg$kB$gpKMTv1A16hWm+p`@hI+Dy^Ca9vuKpg*3jB40U`d-g2t3b|j@8E1o$LKekbVC2^;w|4_np7}_NDbLpe3edA(UT6(IP0LqI8^(2)lj>C(haFaD4QU^X>O<UVZ=O_4F-~jKXm*xA7t(deB#d;gL6Sgxcg4MFEYNrHfk!m7H){f@Tm}J|bMaCd3qqQ+%fPA9b^cau5Y6P)Or=%ia3Ux9f#NJ9d7RrL@5c*{}3I&Yg$Hk932MyH3MJkkCY6<z;{G;zhY4@}=iwTALE*W5=~8#fg`gecBXpo+dt#Ik%^#pyxT$sncVKdJaJuIp-H@{%NxhgXo%&K_mQj-k8dx*U$g<jCv>d-DVGX)$2PwqRu_fLq&S+;OWFctJ|=oi30H+@Wv!6fk6^E2oolv)GBCr5x<R&zBv1Vy6Mfgi?D~`2+HEC9~VJ*9mYfi){*PU7<%(;+dKN^?CDFYC1p#ZP-*U-5B<}}5Bo&!P9HwvKf^~Co_`%jJNKmT5D6T4N3Y*}(NS+a{uC9)<5T(buvM?jZzoKIzWny(8*0I92%p$TRNiKh+j}-S{xPP_y(^CKrZ^7sI9&T>xunS&kG-SlW*%jw^X==iJWumI?J-U)qGh;Um#%m8_1Wi`o)7=x!@vCSuRi?i5C7)Fzy0v<KK%O+|KY=b{P3SX{O1q<<->pd@ZUcC_YeQ$!~gv7zdro$5C7-G|8;stM}(s<&fdH^`|k5^|Jk%C^QZ(hoQG>dTEf}<mR6p61O<)>6W1xRnF4!-D0_4h&dc?!^ApzRC&%4pPD;#{m?bg6b$k_B8^QgCXm?TG`n1E>Z)lej=lDW^cY4H`dbHiBsbZDK$yG5StYBgb6p;SWJ0S-CfE%MrM+pYZ!oU`;!@@r@!=dSDBBXf-tVFLK&%m>%FMoLYI(Yr{(^qHH7mmxUsx>VhpxR;VDP#rW7bKAoSEQLJh;m1734OOo8L!(jMSyQoqCzj2Ru^1=m?h{smH5mVVFMA?uXo`sQ3;wNwaHiMI+9J$2i1c-@sSoKsELSPmcH}U89kbOs=*=BPV}ZE>NHDl92$4wj2;i2bcv1T<b-zA7O~jn$&hAwP84n-!^)#ea4u&V()iL8qK4y+PidXz&UiR}MAU|-h=5%Z_O<uBJ&%~-Pd}w?Pcuwd3faabZn5g~(s_c^#7chz9b<S_EYkqaPz^;10cvHzcTtJ<eznGbML4h4rzdUVXGtKEkmip3q4eh*lW=sy01!mF7**Sn41qVad-HUgEZm**z*%~Pz_q6<d8+&0IZvj}YSL^7JvA!o&Iy<u{iWga?0BlJE(okDEBd>us>oQ>gqkIG<BhzSz9bs1W|kY7${#{kCelQI!9ReFbD%G9k!7opztdi$nI?V|CbZ$|k`n66;5R_kjSsQL_1fz(wbp}ImC7;@v`|2S2kLtb4eW;V2rt}@vP!z}KY#w>`OCAX->Kd=en}$uEFt>ux>j*{Ex4lzr=Jk5?vboZ*txGPi6kWE^Q1y%8P-=y%4nP>(Kis$m&@nLWrf(U(2Q1Gcwd&7X^12PCXUOTWT1&NBLT8cd-{e%T4I6NoYy4wfRL6XBD{cPJ0Nz!axvCI?*kyS%o$?^9?dT4fjfRkaO+<l)`tM|MV=(~_(x)0kAz9OqsPRx_`i&D$qk%PRr$}gXP4*03+IV58b4Om#(1lLNzF3N`Xn8dN)*6`L9g2+UXmW+4*ems-0?%8@u3nYYQmXzN@KfbQIs1#*2~tpx;qkq##9f@V4^+-g!G$0BmicYs;<4-Qk06Rh8MbF2)aIgxpRdKpf9v%A8~Q#_}Dp7Rs3kZj<X_i-N)wL*cmt^8$VVM<<^Ujot&Tn!Jn4fjHDO6QaLsut>h!mp&>f~$htf`(X<24Z>#4rJPeeenlnzEk1nX|5tiw(wbd3ru+4Sx;+DGa_57bn{^Y*rt2CZRE=d!uj_aV&@J@$JlNkEtC4C^VWC}T@zGG;!ym<Q0N!kp)dHUU-&c1`J>h@Th4~pBQT!B>(KtV#Zrh2lAW&sl+{hA*1G&doMZynx}d>jxzb8|Jgj9Six6+xds#hynLB_jcW<gUN_J3Kk=)xZmrTX%y&W;|a0SO?d$cl$ODw5q>v%ZH${YkSv!|J>T~B+f6w{7Ud!Hvc@%=i4=HdA0LDW^w=-DuG;+FVv0@Em+ZH`kQ7X43UsFxQvo057+TqSONZk?$Y!MpGh?y{z23Zo>)>ME*<y!6Cp#zn${W`xp#=DK<mcD)|UUo(0+M6b%ql#nEKGDD^mU9xt@;WYkHG98DUHa))g%(W=!SPt{Oe+cW--tBoyMIXEE`^+n-tm&!;ENo#pkN`#iFHvWW#ZJZuXSbDI#K(k{`z4ijQ%6!QNsCB)W}jCe^1Px9O2Ijk&gL=!s{{ZDshB*oj-a)0^=JYralw)mySuHE7-vC_BJbZo-ns=hKWnCVJ6Or0s(ps}dwRdf`@9(6#;^j}SN#t$D>&A`4zV?MnDGpGeY4Jyy=nQ!#zWNa}9d(Deqs4CZ>Uo0IGko!h3_Y{S#x{&5ie=D^m%ovRiQri{^epHc<iDN`0$kbv4Tt~|i41**>$Q?{_gp==D%Rd?e!-ksGuhd5UbSN9O#7<pRGWJOC8YxMGEmzQNO??8Ujy@&TDz#`n2LL5@a07}{Kyf-e#P;Xh5Y}{Ptt5}w8kO084{K5Y1ICRIl9fB=oxE$gI`25}%#q&q<qZ&S+$h43kB4`N5Do4Pn#YsW#i+}hzkpHm&b=?A2A@*~T+QD46|<dw8PWi;=F60o4PsHmXbM~LAV$K^K)#Aqm`BPUE)1aXCSvd9SJ3sq(OAVVhziY9@W)VTqDB>jRiCA7Hkga#fKL1jvjQyx<|6Pr)^^ckx?VV!d339IuB|+_k)W-Gkl>LN#ONbeQ0&VW&tC;E&c1vTeE0mTuiqF-i<y9e4}&x&!D@-#ocHGIC`@`6+$gprK&wsyU^<c`h9q_7c?uC^O_Z4U=3uZPw#=<zq||`Ss?`?{yfGLqL`*`%hwt|2*oaq6pm}4=R<((+W*WaLjF4_d7ZvGICaW|4gS8{2E1Fcc!p~ov4TmF#jjHKlp{zQaZBg=gVDb+|=fpD7!f!}0b5`j#FKTdQIS5X#f{etncpWV!wE2y?h(i%K^3EqjvMvbS*V|$>eUon^uX}m=`YSC#7A>j==s>Mr-$4WNyRnjmSW)=Vk_J$$qJ=_XMTwtY!+y-o^YCEP<P(QtJNr4B!=^<7XdVq{0|4t53hQOt5jx-yCfEI`qbFw<QKv+5Sq5|ngal=1HVV(z2!P2o`&VxjL8%V(!Cv6OQ6nO<0%kL59l{}g3Po8fISn+&w>Uhg@_c1!bH!dIP*tt!g7&o-5@_=rbavE|*;aV9;#aM0jnTL+TI@SFR0MF{;;(HLI=HPZ+|kHFO#>;qigfIL-sZDtsS$?PazJZeMENz4V-a2E;ewCPXyNsegH-gnaxq{_DP%lv|0)}5Q3rq9V1o9bw~PSehaH5V%g|A6{k5rl^2xr+U3$}Af_x&XM7m4Z5<S>v{P!+AT(<D=1nR;kZ9LFo2jrE<m9k;%evd2cq-UOIDp&@@F2GM2@V|L=_En|UpvTnz{I-mW=ik~hPSA%m8zgY_P=g5AFWV3&qSJ<|MIy)JhhAe8!k5yFR%GV+^E82`C1TKi_(p9`x8##M*E+@XzY4cS5r@g=>uv7VC-fn9=fj5eGTtc3VG%`H@HVCHTB`9E^lE@tvH{%j?*`+CzjH_k2>Wtw4cxy9FE7_oK!WMte*5h=!7I-p?RmbXt+FHy{&+=WIfh6iPatf~LHmkB>MOdSM<SxOOip8El#-%+Qr=C?9$B)fR#MrjE2!dfHxE=3p7Y=Vh^d~a`KnQCW!F01Q|qQh_LQC2qJC1cO(0cCix_Hi={+goKct}4#FH`&)R|hmQ7Cd_PTOFt2>2A+O)@_$!aNUe8KD+9KAX}*K7Alnjb;uSpr1wgW=rz>m{rA5t<#&T&+X%?KlQe=%XWubS}c;G+Z`Pp{mpZjz9H=@a#Q^pp75FHjCF$~Dq!g$$vY=qgS5hs0AMN)7m{eg%-~tNPV>KsVc3TZBnNQ$Hi7A98Rlvz!6g8^sgH!ZAAkBOVc^aAggU>VwWI}m{E2=tk|(3lseUrP@bCu=;zGAfkN_zb)y93jikBq=NACcX_7u@l`}ybnlm6HJA1|EQE$KV-b%cKx4!{BjTjlBYa^-ye`UgJ4diDH8Wp3I~XE9CQjn4>MX?B|%!d!ZaLmbb?S#czSVBU8~00mW51MTba_4Tl%k-5PrlCbm0owJduub$zwJAi~k`WP*Xbi8U*iB%QXy(DO6z_<C_bAIPM>bJ{{U=)I-SBgOggw=_jT$(4R9zH%Yosnv{7s9tuo+=Pwzgl@ze<4E#2oREJC8aIs2X6ha`XP?KPVkFL(%dYfYtk2|H@<vO=hg(YKDvf2z~BQ9vUWmsW8Q(JR9_w_aN!fR*>2pczH>??u81eC!%gPueFF5F1HA(hVSr;xQVjD2oJQD|Vi4}eVAyBG(FvVSAwb==iNGKTkU~xp2~!K;?Pp?!Vw_|YrDf8mimZ<sM1<_HlsQ=wOTD2PKh<aY{GL>7;#;I+Gtd?xT;e&~KWm~72-*$g2VSzt=%Ow!Nu5!>4rr>YcQ@4)OISg(3W{?=Fu_4&5pP79VS`I?wZDK`0$Q4>B@AomHgFQbHrsd_&e3Gt3Fo*DCv1}%%vQ6Py4g$9?09lwH(NyQsnV2(%b!e6E!C1|vW87Ic~{e<Fzhnh20t_XL}NQ*vzJ7DvSRv3VO!HyVNqQ7fzWcXr-Tj@{py&Nl(HG*6nGi(0lsV`sOn2X#sPelJl}bqh`SVgsz}LNh3lm@bL`UmD$2!j#7D2dRlGQL{=|Zh^X%34O08qRhO{gR8Ke1CjTyk@PT@Kg%(RPyxE%?<ma*!7m!w5=uOuzzO0kH=<&kFx<rFb@f09}H3EKgldQjL4ajZ1uX_UK_m<LEaQ=S-X^KW`%7|*>dT)<<^DM~mva1pchq(^vb$OoGIbD=313|Ovv>iK25j*HT58M|bCJ;5*e0%Hm7VQH=srEWxSaFy5~5?>{Egwo!PU#!9`Iv<QWh^Fu?v22s@c5^O9F!?>XAR%eTG<2w+DPsD2rz&hHr!G9I7p|DHhF1=MvM_0SBniIm0draL1k9sN)|%yM4~^NZ4$U0>eBAJS8Yw=aehoW0N?Wd)6ZGd5(I-itl%3SD+x8D{JT5h-f>`9YaYjorUu}~sz0^b`nh%%^HlC^FztGHQMia0ARlvy_C<B`yD@wo?w}}(ZphEw|FMrZIh&Mj=3^&5=u!Pbv&hEq$7qZrX=Z1ZU_?Rx-0Pph>RvGMcRZ=-EsZ%^<1uO_d*;|5N3W+dgLN+7lVkJo#DRsfP(O2FY0uW9)X>Y!gJ`18f*Eo$V;!TV*AI9ryN3uEAS;rCR8TxXx%bmj=NPi&&5V0mbmC>_Z1jGpLM+EMU)?T-oN6Ko#+8hywO|(gKA`rgwT_o}#`|)B2>8VvSO4F6CqvA911GB7a?35zMRP=OX$Og~9wR<lKQ%Q|qDe?DM?=DEWg8OphPPl#{jDA2nZ>+SPzVkCE8rnQ>Y#M&(K?7o>xbWWy8DR1_wWT$)$3$_EH?uTd8<h$LV#~rWIDugh0*T0OBq|1g*t*maVWe+cwXj>Rv0j4JUY)DDYuZWc8FokC0qIbE5hZo6^`0f^yYc<!+V@(Ep~&6W=NsDn*XPMa?QQiK^p|yENCG1wEb9=IWd?BY*F2u#aabK0Vn)y73qCW#$DeDqH7$v<1NqSr2?RyqJjMA{bpW47wBwWqd;*u6nR1EeZMjUuJ8nko=aQYRlrwdmi8D5f6d^2HAtDs9-6~#3wPScTT8jljj(ng;1tblZLEskAn&jLVuE?b4CDRjYk?_v{r7wSRm`{Uc4{-mV;<pPgO5^M8pIzfj#yhGGhp3-yTe{bcbr%R>5i||MLAHpf_M}C3TZVuAqg~n<NS{0Ev)F=jpi!HEs{;TTz?a+gy1Uto7Og%8NJUM^I-vr(&#-`T+1)nnulo$SKEiG&X}C)m*4pF5D;6PZZ`9~N4~yuoBM{OM!x$$1@Dh<NiXE7vk9BGp-0e=S9(j~}wp!uG8~)@<49gUgN@OS`@|!eHK2&9zCE^nrp%l^*#w(<?=B>3Df?=fWPNo_^;B!MHa<9o;El*s~Rw=_|&SuZrZ0%Vno-1e8dUqQ~>xK1v87JX--2k-021W&K36kv`$W#^D#7@{vL{G$n+dc;Y^_^`I1*I(`7%DNT@hEo_-p-hl62FZ|L0vdsz53phgCQYD!cSe+Dj=N*2WLf>gxWPJ0K&$(OA_W)w2?mRi4)<%uOU|CTUr3|2e!`yX2deU$CquCsu(bhE!*bQ2cW(EgVtjVUxjSTFgU*>Zu!I<l5cVHOJ(Wx6?nvL#WVCr&E>9qcvV>|ib^--IoG=>b;S#Ol}S(1B$%z!Ih>Xn_<GH<_H|u&M=!*rz-FPJ3d0nIjnCk(J=$k5rBZP{07hMw&O~C^WPZ3U(>blED`5qFCrS`Qu$TfW_AN#fK?5~2!}L{Ph{hly#Tv>A{M!Hq<y+EUX;Zkh=jSw~;BXn{fjYEaHVjcNhon7`5&gaMXR2tl1jbfsttNldBUcvj2^;K951Ma&@mlEy+cI7kJ}}z<LZWTda69;z_>MDP^&J@VgKR2JS<z;u90CXt<0R6a0`e_j9M#XTh4g0@Z3Ei5`hoZpkb==<l+w2lF9Co*3l!>01n&+0B>loF-UgYW)u5S9KB~c5-`#2t@*b0Iyj!J&WzW8S`R4598zY3fI5*`D+2^wm?ofFskg!}B*<L!dj{<Q>rkos(zklAZ4!`<*oJ5k>dMnb12qqI}S$;yYP*G5`e;(h6Os|6w#l}S-TD{4+B0;GLQ5AX^gxkx2!;s)m;XB`!`oyt{NW$qf4yU)ENxW(UIl@-~iuJ{^rxJ?2^|fA*Rw7vNSpt1hn)m1eyPLk(oE>;u59_soNqoR40bVugEX05Z@fjN)Y5FXg4#AD2+Z19vgk-18f<(6Kofs6Qo~qB>ohXb-ElQ$Dg=RGzJdEuome@HAiBU<>X?2jymX><g+L1>7!j;eVn#s1abv)OK9DCKUL1<elUvr$e#AR3-cLME1qy1BpD&_-*8O2d<(M&^Lpv8x*JGCPmiHwu9hm$56|8z9=^bz+O>rsb}L8j#t6WBzBb>xder1a9#No|3I8g9!Yio`)JGL)ev#t>I0NoG@t-*#nZTG12IHL4fzmR066|GU=lc;m=5KNk<<i_W9hItkZCl>EG8%oY#j(rcr)@?GY@-yV!GeWCb}eA#fIqWLcRdxhGX>Z#AkEGmFVqbk0c+6S15%vFKOeP@7zNfa|Fa1#Ur6$R0T?>WFpVuC^yF)dtG6}I|v%b+N8#6cnW7V%G*bXk0yDQWK+wo^RR(T<+810Je)z%tzdTAGH6#4!BL*&X@A!;?F-3s`g9Q52S({WFZ8){0bf44Th|0p@5G2EnCd>b!ezpBz-|tS(|GM~-RB&%IXaBj*dvWY~X5wi+)62vtr?av6djsCDA7I%Ya5ggRUhU%KKm4JV7zjJQps15$(uzn3v<x<kzfnOF>!9-x`d@s`B;yyR$o>5j<}Y&~F&gOTUg8efG4d!s|TlNFuHq1Nvm_m&S-;07d;Bmk^R4NWN=N)I3EQnlulSB&KnW628;rR1bY0ny<LWfkwxWk3(w?hdVT1{qo&LK-LPUP7%R;J^2nCK3t{%}=Y@+7=QSQ}?7*A4Nh)lUIk3{B%%v&caXoKnFjXcVSm`se%@Rd(u2R(?5!bOq(m&Q$C=)bB=rB{zP0{6Xks&ANyc*EnwoM?p9L`#9@$%VDZ6@300$#s{3sYNyJeO^#Hnk1?|ALlSeqtebk(L`^N&%4>LrIxoD+bfsyxsm#_R$Zoc@X#d7}Lxy_6?)?v2cn0Fx4HL3q;A}%9vttqras&xq04Q$sb9eg>eL&Y0v6)Wkr$ZH!agvCy4@sss2)uKl^a#B3ol~<8OvUeYTsqjF%H3M3mU)4fBsb!Am?~FaAmnt-t-(GnA_MxkIx6oj0x4f=%*2?v!HvaasDGkaH&YE`A;1aB9PFS{J-|IvL6ezJm+dyIwh(B{a9#hGm#0nvWeu8M=xXaN)Cky9S-UJ@eZ`6qcQeD^`q9Qdgt}%4GwVr1-Zx^z<iYli$qqx-9?wp>-COh~TfaeiY6XkAF(|~mH7lKmt**1u7va%8a<$T}-Q4pu<mo2G@wqm2KiY4fl<C=?Q^pbAMQ-Q)hP&U^wo{btVE6n!U_w>Jm;AoGd8_Q6}UG(cR8J5I@UkPu4S~F=LUk1NjjyoWJ;irSUxmJ%I47BYQgrZ)TFAko!Xkdj$>@qGmR4F;395%!y?QA4DNa6M$mR5AI&VO^5Q#awLZ*Pgc{Z)(GZa{G4rt~_n(XFTl3Upf7_8|z&s<oBILVxV+!I3%@YSNo$q<s=g=F=D1eRX?{qBuG~g`qr-D@j|#LSva+w2?&&1YT1LmT81Cf=Ps$Oe<+?DQ@MsdiKN97r~n^NmV*yrQcGKSbQ;t-AW5<^k!mMtdvn0&}U*^*5(2pP$<p3`u6qnH_v}KWAvI4)}g0ec-xn}9nK}NOO)(JXL`zz??D7etu%<3f49oe5bOVOcQ(~ONW9zhj}2JFeGl*ddkD0up=LXG5gt_gi>M3lO4oLoy$8*{b8p_YHQNF~!ys3mpeSCjx3Vk;ta|jI*IGL+)(m077qzJPI&}Uxm4bh)Y&_Ir*WqOlaUkJ-FJ4{w91UJ{xDa<7WD@WkaMhfW{$bn7e$1(ZDUyI~{k%uR`vDu?3$Tt=XQ=wB)uwT+DtL5s^vw^a!4IE&efAV7k>2$-*QZ5q;`BD0f-i~6>(c;6FiDRFeTzzLI!n+R$J<Tsy*Y+>N$8R!{x|7jyS99BJ|`J)2K<ot)X!8NDC2tUzI^uek6vF}ao?(BbBSbdsAm8?d^C^jZ`4izy+;l(!m><)EKSXk#4-v?EYp-Gnq)vl^QRIHR>qr6P==S&o=tp;ZAO}k=bO$N=2Xr(H|5UjFJ^k+4aHd)aRhhQsHIg)lLU721?@QQiO6ZShD~N#Wl}tKO!sU=y8eV%&x+k6HW7P;A=nI4BN1oD)~f)c*GNI}&5Ku_Sh=qs|DkB~hCGGq$axX7CJdW9O(1oHR*3+N#*c>s;%yNe93A)iG3<^=YPX2XTk&vYfWUm&qP>;Ki8>Fe^5WGEDo8p<b5za6Ii?4W@$Rzcztd~^Uh<2nZz`QwPt4mPEHS%POtV_yf_ANGA3j^_iS~SwHo`IrIFX?XaB3)3ee5HTU%-1LDu8&G>vR^b1uuII!aCPBZQYxX${JhRKq*wAefJs`{G^P-HFhD1RoCN%JMUAA$H(mdjD<}6uOY<l;$r2>cU@4I;)rj?HobRb(pt8kI8moPC#1{HJ8Hl^Yu<*K*SrH_K_ge1MY@|u-2i_<@&WB|#7M{kRdI|2aJ=~;Pk`GfvBOULz<$uOW2a2p6rpQ|x^?5+-Dt3%klqJ1yzU9cM!Nqz?wcPyv3E~VlkYXHK6-w5$VF2wFtgh=v-rV~q^fUbE4V(9nR3<ko2n9qq6I&k1g}vd_)+=3J^$wES7$HJ-i-bf{4ipJUA2h~%HD^k?*nKJasMDdFHoWrpz-|xYVv}O-?`N}ipFO=iI;JdpARp5TF?Ja7XE?Af?0+j%hR6)j7G;=a^OkOU-;~yJrBxydkMWZ4`$otk|c;8_%0Cwq_J!T?6i((8+D6vK~-PB`J$ty5r;_M!U3C-hHhZ#y^Krat0CebBaJ+=gq#~-3rBiz{{R&VhjO}Fv=j(K1e*$gB@!JVu&WlAQ?Lg>1GoE?#&-7x-juYr0yVz6k5LEx+S{Am<l(XLBG+~+>eNk{BKAz3bD2OD$HPAEA*{ga`$dytRy+2f&s|vgDy7R34VsGX65dMmiO?J94+(cLA}NQ&ob%5aQ@(!i<3+1U0a>3gxJ#=Mc=JlU(f~W(`jIA|U9?uT3KWobYYxtD^&;>Juc{YvIQmvHTwpzIYpM3idfQ5j<MOe_N-{B3m@Sp*ol#3(NjQGgrJMYT6ne4Gm`vFzCvo6B;WUKHsKZN`vsD+&GK%t+<jwKe^PM*<eKw0_<a6;neH$eXJ7*ekTuIRlA)N3=<5eFOk_DkB+o=$#1G9Bv<<7?Wz3#+zBZ+h88u@3Fd8B+uI1M2Q=aA;pCHGtpSZH*vO+&Q17V*54QR#8RAO)L|F8rA`f^yc6Jd`BqMRZU}OQQ0A$`uU!QCZuKyc5%$pEHe7hlTqTB5^o<eM_Wtb9NJ#Zf~HoGeF(QAjPOC2GWCZGDONQ3ozm!)@zaFCA-aJaFUENKK8R=^n7GOw#EPp7zY~a>V6g?hYgYTqUp|@(fePvF@cA0yhY#&jlLgK0TlSCT@&xePf&|K?WrVe9PHX2W4AuS6`;Yhha~N^&*7{8k{*l{IcFvsE|<oku+dwK@uE}EiiWJyH^5n(kEJYyVAz(z6541c<*IZW_R6ZY)5d;!66Fzgk_5<XvjvIylJ1uS5e678_G(E}8_$a-fkL|nc=O7R9H~56layD#i5!N70nirr+RwPXTHKlbDRpbIVy+e8bqDLJ%PRXkaCI1&4^vj<h}#r8tjYS)-xT2Ig|emr8{C!g!0kJw_W0&h+1g2WewA4s-Cq*o49YFUZMmpnFk_lz{JPi2m2Lke=#Voqu1c1jT18y)=xVv;edi}%@?%dK52}pjeaXhlniAfW7%`}_c+_zEmt{G6I6>a#Dr8<XD}9Cz|0$(f5&Y{o`+?Q1XK>oN?AM+l1NU06OSs${H6u+Xr}3{zg<Cm$?QPOQjkzaIWY`8xthJT0<MuAol&1N(;G(<=gA99S^k^_1pEgY%%S)f#DFdD8n31<idfZkPXkRuU;R$i6sSf?BQY{o|(QWv1fqxY*h`|N2kVzvhr?GRp@wbv}blYwg-$d&`vK>rsJfAsj9tgUrK8osu0eH>$43B|~w!)kZp;Pf%uSypSvCFeMN;JG!n1Hlmaoz(AzNoCd3+046yny?=t@>C#luZ`7?CJfo3Jd2QwfP6D%|BFazSldaUxiO8U$J*~U+*2awu%1QQ^S!xGG(t(_nLX-RbPVOXpr#wBpxXt2qc{r*p6;b?<W|%BaTDXqg8YXmkvzLcGy29+9Ly?G9)Hr3o*RWBh#4V<_DRN0*FMeo^ZADD5AK&mN>s53c7DU($0TM>;&G{Vu)1^z#{s3_*#J9glpqd={v|%lUX^#&Sf+vV3iNr0wTRzT=jt{w;-oR!u17Q%O8ut8ZAsRJ-OoI1fjFU;{><XQG|2CIZa9l(On%jVma4QQAk865kR8s#ZOL=Rkv3d-%n#m{_55DaMTWw`X170SllM_Rh}m4whANvisR$c{K`>>=Nx2<sI<G}M?~s!_)2kqNs=#_Ngz}dd`AYp?98V|TYEOfJJZ5@Gw8k``;HzdLy>yIO}<wFIfX^?cCEwI^BLQyIr_7w*AZtgdKtA3OxQkBHDT6xxVyOH_=t(qPK!_kA+&zvvfr_$2OmudE<xTwPv*EG<3$|dYS8)x-02doCBDtXSr$6jTh@waV!xTfns?}k=Lv}qXs#=e$cQs4g~Z?!By^%*?Y<4P)@Uu&ThnbCHL^)vqf40`6G)F1cZwjH7U{uTuS*swT=*-RAo4<opdnJniaFC;IP{6q&+uzbzeLtBZwEVPG#T|rlQI7L&X024QWcEmaHy5n(B*KK240rom5Ni-_ii9_g%xZ~aB_e&{q>7%4aKNmWg3$>X?o{1(wb;zeOm(Kf<P7>|0T@;$<NPav97%;y1CT-O?uu%h0QvgxdMj0>vcr6Tx4T17hE7yO$8-)$XPWjz&Sb`n@Yug;g1z{qDEp9>hs#Lei4{|k>mi><OS25bF_!vU8^r7$RSn!T)n#TDt=&)gb-0NcW9SWWgEA6f^~I}Aj2x%vEISCGmVT|cU9qn?)AyUc}RGAIzcX@>qj3$tgU3s-ymbWyP7zM7&55ol?0tCwrp&te$RWa5ebgm^<qYe?8*FIN!#|-5lcrH_K9ZMTFEaKbpox<T`e1<1KsWV@uYDuiRS9oL8s$~YJS2+C-4`%9!O44$UuJ{`wzdVj#F8Km&`@i133hD{`}ZK{bnC@8$N;rrMZUk9IaL2lYPR@o(c1uC(gr2<rtTPdy!EBv7i}IXVfA8nQ1jIrDtW=)KyQ~RV|?k2mJOKJO8#1*?ait59?jjj=n6-zgxC~FqzXw%cxrkT53n>>!!e8bRgrbm_9mHcw~uWOz%MK&SfBnHEn~El0IfA`5HJT2|Y9<geu((jbMJ|o_G1<-Y3q;6MW!w9URJZHMzp=7R5!wV=5~uXYf+k<QHc@5LcxAOFU8hWt1EY|E45EPqfKN1E=ZA3Pa<wDn9Rzb<KdICpkl{+|Z|;-Hd~Pi9dN6zC;Mwc9T>xLPxLXSs#xOeBcV%^!l|fiGWt%cw9IM6R|aL!-C%`+6FWAb6?m-gzc20leS_5GKI_m)Rdbc!1iaFcN{P_RuRs@abg8@Y-9-Hb9CP6;Z|EMYmIK}RS_drE4t5R&WLTyFl(l9v;hZy(kIV17zDD1+uMS-V5W9P7SFE&b})3=RF=v1uu^1ITt@O7yW?SXC)7mD(oesC20g?LJ$>mH2^TNM5~+@hJrJR?OL0}^?;VK>Ltv~jY=<{4%BYN*DAm`6Pzs3>3PC4oQeB;?1zo<4i|-D>Ee|v5KTs{Wb5Fey_Yl~n!PI$LIp_@T+d4+g+~*mIDO{rL2iL`b`lR8BT^p*9ngyeZDe1d!R4DNuRX{oMWx{uCDY%rfCB61Vzf!EanmL{}<Qv+?Yeb7y;rlN4-schlt#QS)X<q^5%ZU>+3dMUd{(U7_&t2puAsh$Suydo~2ch@852$HEstcoX%sY>A5tCmtx$C`j-MNc&+Id%ZFUO?ni?mNoRGD=$%Z#WhUkh4q#VC*=izH_uoI@$X^!J1~=<J02oR<MF_?s+5U3Ie3s-Cl(fU7(kE$wQ`xdd~^ypitsxsE@u;uGpMyH0=`B;u$|Sgu<Xg@u7zMNTwIsLhYBoRi0HpsHk+YY#=?)!3-`JG~gRnl>R3VO^fH4ftHc0OMw%M=ld?sC4Ze&ss&mvEOwYia^nptLRfb>1jv*Rm(;v?&?-8#yw$DknmN%5(48^^ih$OXpQuGN~Ic~2t7g4K-?HAk?`&;PC_K{<IYLo^wiZnC2TuGqA<9s6sJgLQ&TG}63RuixR3K#2vs0$1=l0K9Jr^ZrD&GkV^2M%qT6*@Se12jjJ}mMx*<KCc3wy{6*Q~y9E;J8%2qPd3jzZzi~7K#47CHZ{yc>NZra<H%fVx9fD>-5>Y8oPXrR#{w$^!%^n6aiPNSyT$5<HF7rd18KBl*xSV`pU6&u~mf74-{;Ly?%%a$1Lv^Jf*kjDrdrp9qwEiMbt=rl!6=NIRyTY<{z%WE=Wg;tXKEKr)OtAx`uEy^HX6w_W$eVaZsX)!(`elQEyIJKRy4Ncl0AvCwsKwv63RC1uAC&iJ{H~KcAIP9ygky)#3r^G(;I{UE10=)otQAG~3wszal<18kPH1Ru?^b5Dg(8oSPyS&bRX#XLl-rkP%`+N6vvactLnzy@A1md23Jd(hNW-PZ5)rU3!>}uG&3ynF#J#IC-$4D7-&@{xFS$u_i%o{-;aZ<l~q7u_N;ncmaS5x!ZlWWH|aY38l62ZFYfSRH?)wjBx)}OM)9}bQL=h(cu2gdN|Ok5T1W4?%Oed`z}IMP568iUI<1s<Z$$MqdjPf{WaVy;fRFEk?!4J-?MV|%0y`bPdk1ma}a5hPIa?QLvoN1`Tmnfb8SfsvX>+_}!e6Nv_y8W)}bLj-bwFiUj;fQz+fx42;k;ugnVE@)aV^C&`Oumob7zCOaWaY2;lj4*@fMiHE7Ak6{(JlfEJ7LKJKOdRVP`(Rl<W`@Hy5)!_pMSXApGt~m;Zgcx?3quH5&E(GKIHCo3#8L@rql>7U1i*A}aobTO9^cfu%C9SCOk`?dR>!3oSzbM}Jk_Z$K2a>)1_v^r*nWVkn0Z%xh-lVUtWIbo8mw1mvEbHxL;8KT8?!e8sxnkFBzU@Nrpjw!3lFJ+Pp;Ql_W1EcP9>-j9A2ofHCCQ(-f@BVj>{!5Bkuu%*K6OlquAZfm^O>TusY&Yfj*bQwl`mD7VuX{Wy~tlL`7383}!?k>SY*Sl~P%kSgOmIivnT4iP5zt&R~G=3VSOpDq}Nr+X`KQYFnIjm5-?oksxE{wd@qEx$Gop+=ifW#7T-Yn0IauMh#-DSU%0eKq||C<n^TM4tmMcTkEbiUZmwWByv$yNmrL~P9o?d6;J_YRh>N<Nx^u-R)x;-+`fU{n*h<QMYWNk9wxk#1g*N_g~?Xdm$t3sWqivBd}olA0-hglt%#;<rz-TFH`6g+{S4Y8-A_kGc%r3#s}4_b>4h>*Nh>Of-A=w&OOk_N%vPEl$&O=CXf}s7`lYWVbmAz4@<dUIv)l%-jVUKop>Tzcmb8<+=~vvBc{OzgeAxVZ=g+E|!i=v?EGZ$jb_Jx##&N1zaT?9%&(367*SbrBRLvkUsO?+~`w6XC4=3902$3<_PN#-eMx>9N*JcKg%_rJ$TJbHh0?t^r&?_WSS!tquG_@ODA-9AYcS+T%8~K+$qA`af<tOP}7o5Pv5mCi6hQ(?#a$jkVp3I$BZ#e0ll~d%ltjw-DWuH3SAi&&Pbuu`L27JHG5Cf*qd|88az2aIg2TvQ`(bScD=I#ysQg!Rz#r0OYCtu|AKxG=QT{R)=zAvJ*$!MydMk9b>Uyc`R*X)l`ZNR8LJdh12Shf%JwfT#lFk4dFrVwjBT*d;(JNar~XaKoc2*L&qdTMWn8OPOKk`_=z{?q(&3t8qBzU9icA7*~ISOlSZ2M14_Q1rlcmLVy{`lt=rwQ<Q}F+Dd=dK}=Pf*flRkA;bRyx7}Ml%?|(3bLJrSZ&qk<Gqz;-4#yv*I4JehRPDI>x`qp$=+I63`H#VR5z5Vqqf@f1CWD#y%S09M9@{V&Za$!kTBb2c*NMdhoEo{fhiK76N4t|roDtZz{6qVAll6ARqpjw&nai1t=wneDC8&EErao;3U2(ug5i#S?wUm1@0?hD64}iBH}qJB102sD9@w*&FZJLC(1pMwO8fj+h%fsxFGnMqfY56$g3iT4OhILM(Q%)P`vMxSvsHNayhuXDN`!m!RG4m-r!$q{tevy2z!gaT=l~870Ka8<x<;vi(?=5oVbd$#1!_W}f*<Pvs5DpH3(ru)vmB2n)~v9&CcWuK1U42%oTqg^elFhY+<v|NuKj#Lr*iC<jG}TWs|r&v5fE@|*TS|r^;Q`**+)y#Z(vH&<?_I65aR8fh)+L#tf%7ao2T?*9^T%2nvr2(u#Ylv659i$X<=@!0}6(-7}xY+e8jG`;XtL|bLTv9=DxbxJ#`1*!!h^((@!9VN*I7-gDhuTLXHE_A-)1p8-y2HwI_u!rfq-8$v-(fhcN@~V+XT$Yq(C6OU_&c)A`4w6COa)w5Ya?p);fYh<3|Kf80OqpBw~H)Ha*YF*Mpv$&QK=2jhy=DvHR2Gu#5=urivfj5(4`w1^I_xlwrbEd1y&OR51ZTj-Dq*H@9@TDQ_keOSr*Y|rkKEhwA}r;9ZHIEx$?lVG`;N4Ol4dQd|0SSeQpveBr;cf#!rVP?o#XNs%+^8#<jPJSU_N8(|Qq&XFXI6zfZ&aJNY*z!}9enu;a9J_Xs9>qiS<s&K|olb1Chf=xoD)o;|kG;>T%T(F&qx7`kfg|43c%6uvOSP5HsaVMJ{bLgt2UUvoJ)2Vvx9*WQ>C7L!XJ9IW&9O>^qH;9z4J+1VvG(1tG~~1^QFCn$r04wug!_7@bZM9ld*O(?ZEQy`AlpU>GD7>}WIWv81zU;+@uH|>$bntQ7DD7)G#67<#ypyog`_F>#TrN4jc*C94naPv+p4UftbNe!Ar22K*2^t}_Q*AJEE?HE+uJ@-)dB3TEcqXv>0&!mr#QSJxCW`;@j5LJF%I-Vqs_XtgsOF1Fk&?<nXq1(3sT&L+%9&gE3|R1k)SW#f#^KWjPS<bsMds>7vDJr47NDH-?!z96{1@JnuGj%Va_oCDrL0Tt5j<unvgb&(g((&B@|MW1{;F>0CUh1sg`M8;HuAc?%c?JaG8@{aY*PoKO}p`n+*w|mz`wNPQlX7DuSdVitb0_hr=L0d3+kg$!L5P5P_o)2Pi#pj~?s`93;4~tg>BNqtFTqKy~nGS@79<zczr&SDf1TwM~nScZg%quHkd%uF1e#*}25oxK$VD3S}hN`I)XVaWo-VMiIPlaXZ}pP9^hr_a=F?UmPXwG2ra&ofSt0<Jlz$&P5#14&S1RcNQxDyV(ma3aMi%(sT}?jdt$tX4j3V57?<IcX8MFi+fsam{hWiisxWTh6)P9ln?m<aueU&t*HpnrlLeLC$dv&sq58cUtKq<$?fIZcjESt+EPgpm7XE0qbtey?Ms~wj%Ywi$>9Y~(n|kTSN5=Hqh8aymryK42c(CN)Tv5v5cFZWsGUbpS)z5AH*^0z6V@phb<0G*ZVFAA!y~L+!(g&^sXG{0SK=#i#M8A<wjLGt)88vONuYbdl4f7=vxP$%;-peNEwn275}fqx)%VrqnZEN<4OdTnm+-gW_(f$pcPLR%OiPdv?TUQTk(olW2os<ZlTF&5=B^$ld~&-84*ftLl*MDu@I!8r2CTX|_I+QfV!!DVS$8}#$E1Dd&!fk`BOQN-JI&bHMBms)ieRx7{>pi`X!>#Rq6eN|;$W1<&(>AUK;fEmT72UOOg^Wz1VxcjOIjuficaO|>{Rh!lHLk5k(ED0bbY2Sizq;%u9P?dQc@Y@RV}1wHqSU;^R$A-yhsZ_O0MHPP0o8L#2MF%GI#NXPv=N$-f=chX!YpSb8scji!|iWUIk4a4Ro$2Bmv-vrpEbcuNr+%GDx?NMd4J)Koa@klrV_N!gq5i%X;mZ{D}MpyDZ?_O)9Uej%)>J5cO)LM-IL1omyWw)3)i-wV~ms{J_ow9bi`+3JkSLLzO&%DNeQ1l-9IwyQy=V2tF~JKrTEhTxI;GMcsr~(SjI<z{{@9?4cH<SN171_SMvBp6GKOAqy&1QT4!zAQdmUc3vpw+_YD?Yq6NF`I6{n;}`Ym#@^?BA}$Du%=N52+#|6sURS;g$KRw2!u1VeEgdCREK=>pU}sJ@ON#iKXfwMzzXhOCD5LG<H0_rWZ(NWOPVp|why4L3l9;&m4K7wpw{VHZZQGtTLzj~6tiy@IjNkJlxS{A-?(jTl+#k7_EkcLpDC_WeIPZGsF9{^qOkocP(B|&FvrkS&rVpi1Ppe3c3WEhr&hxetJ|JuRV|Y5$2m`)o(1B%-XO?OHJ2US06GN8YDNqI#DDNR7sps!SkZuzX$tRj*GOe}M?mHXAX>mr29x|af(V@$ivsS=s_$Ie6W16(a*<~Z2s4?qy-#hQjB~Lo?b!runC+|Ck%PK+3p;XZ)+Ud+htC5;#GLT9=fNS8i$5C|Z%o)DB)+q>X#g6A!d>NB6xLorczD%=}jVa{<3=_YK;a`H=`}#WVM<KbQ=c|<XxExD!T&Efb>1+XNx_qw$9(sgJR02Nf-7oQ10j)39syQReVJtRWmoF*Lig8}DzpJn+%`i9NO_1UIi%kS7_gS?=v}|ZD+^g=6`%yU=$jwQwrJ%dxtPyIjLRhLTs*ryxXK5+d3-V=rlTmLEb5fZ{sEi7`4LAVZg)`<zmi&veAF#SYIZ5JubL!lT#Zkrzh$X?(i5KgrMwzwo&L*b^Qy+H`RGVwwi>6wXvznKBsIU!Pzb-25bl@-|yJ}uw8Q+wy${k816x@+XNC`G|{bbUs144+(O1%Kn+Qng@Vgk*2hk?n8H&tP_W*x!+$C`iPI>_1RZ(9cqt_jAq;qr7KU1$0xnRRa9FPZeabNmEvgEAzdv7$fNmfWRlCz_VDe<Fj*Z*^}wfH&#>B$=_D?XR97Pb~m<SA_xY%@DG8O_sekPbEo6y{UUA25AUkbqoTE@>Eozfh|teItABkN-gYrhvQYJ@6__)%X=#c^gFA|_id$g+2b?rscDnH>IP~|PdB9aUYGCWV%<e+E2YH!;<Y02vViJNPHx`1>~d;dcsbSd#o9;*+=d!Iwfj7~^#OIkXPt1{H+|lz_1qI2*7P|6k2E<0@(AOZs=xPa35tbM@1!a9r4IvvI&SJLfFaO^qOr5}LAKHT`pk&WZ%7QxZ>JqR4h(FnIH5v$3(sw=haRa&RWq+<2bKX~CEvN&5B9B_-u`Ph?KC+rH6@g=?kbX79_p{wmeC)qZ0Q1;`etY;_oD7us8TRS6|ptk!DQsCB~t~@*Ag`!a!wj)+2TgxMn3P<Y==9(my~OJTTEKM5bw<F(6)bvR*`w`y_Kv{t;M_AP`U(PJzO4(0jDbp-b&VBYIJ67Fv0Q`uW89ywZ1srQi&xHd<~Fyj5vgn!))`L#Xb2Yj!mFNLt0A`e@2V2+Q9cyU5F=AC0m9`=^Da;8lmJ%V-+@rViCvZ+dKzvVEI&P|C0uPRMIvlQYO|LxlAVPw6%?!FZl8*oZQ1D6J@KC^yD(z24b%?vGZL?W>DXR*4rWr4-VNBT9@4My&gB^p*yhacV5?O6aD18u{=?@Xy=B<&^H~{`6PyW&UG%-h}Ab|Dp%auH<>g<;r6{!a<lZuQ+>xYE(-r6`z?2-4n*hTxf!tQX6?ciO!AG-5%rhbbX)uyBvb3?;C^j2`SPSjP*h2E>ACUb{uTGXSLT8CH5$^a(#o~S*h=@Q#Y8i=RJJ1#wDDkPvC|5a5K3W1ODGm^g-n?7s&qUi1mTI(_RVjRwt8&DyN(!!S_AL<HD{i8O>nx1*=(jLNtK?povyXccoII{v+{<{aIp-u-*@rC&AcjE>TFgMv?cGuWu9&&lZT4tL>87QE7pzjkc4yLO6weHj9H*ia0Tl;z%g-4FtJ-b&njS=Vn0X!F}%uHB*VC{J5{kH2l<eUhgdZXXXv$efnCT0Vm`y!bZX-gD`{3az{4eU<3C-5n;%_i&xS(trhuL6rlV+Zs#JeIRH-*Y)1nXWbN|~UdUi`f-iz<t6v=|lFVB1HyeHW#_{>atJ9KyPo}V%;!*#$u4g#k-MwNt43wT9ka|H6kyfgGw1`uprA~`Vnc1TkksZd!mkc#vx;vcX1u`4C3ETpO}srp6*P_cV}&^xj1skjvQF{_E6MSLU$dsH6o)F;~dtani}gHhl7KfkcDGO(~*EI94#x*cWB$(AI8OD!!B7xyi(!22~Rm_*FPd2m)Gw6P}KtBW9#7}sL?Lj((OR6!Xm<qwB1AUz*`A?rRf8~v-QDrOGifiumJs+S+}L4U9dA<v2Vrcjo+G-D$UUa@mdDrcD1sf|mBOq0TK+c4_k)K3ZTo-dxVm?3Kz5Fyv;&O!dcLZ3dWBUs>|Icm+L!gvLW!3=}M&P4@vRU~ehR@N75w4xHhd5L8q9<Vh{rlgS`w0(}WCJ5;nv0Hm549x2wT`t>~Ut(fdw&6(lr<`<jvF>Xb$?LGRaT|+uL#bCUKd!ARbuU9{nhW*`mHMa6M_V#j)v?&T%_Uf^OC&f{w?nx-+^vxS_xC)i<8Z5huFij3l862=<CEe~I1<?U`N%%{RlcyefUkKKple->x*ryyYI%gv7}yDvkjqihPg-}v;pf(tqFQfhYGrtw4n%H9H3xM}b~<lhtilS{AuQyMTlaJH<Z!-|BXk+R`WCr1nWLM;x<T$c%u;4ef{ws2mCf&_JeLtOmA$C)X6gLWovq$-i?=#E`o1#KG`4jXw6FZs%Tc?()D~-1kf8JT&Ywk=pY(MG7eee?TVmBeio$m6+|h5{YX_~d_}P2g+~HkrmE!M}XfMz2-eMi_cHQAq!S@%Cox>g1y11!Ea+kh>A3k$z8g{yF7ZlU)0Sfh-x0057y0?(np6jOPn_p#8HWR4YsNdfKL+;+)W}OqTiFN-i@_ey9_EQyK+gXmUZ|8+PINz;i)rY@VwasR{*S?m@j3ur_p4LXiVYehh)Q9?jC+y&yG;Ds|!_e6MrLQkijNFwq>*i9J&f1OpC^<U(#>$mloip6?g3J9hieRdh-gk+>{qgs0pRb?!Z79pC@AQ6w=t@<$V`^LNEq7YLYph%+2~c^R8|UU-$e`6{xuL3Q9+uT_K2<bUqHkfLV86WGek95|kf_$NyYlXbP;0r3hZHuo6<lfifq-h=Ec8Hu>6s{D8|-G3aA#k#g#71YjPHT!zI&rUqhVE>%QRI6Ys&X4@AZ)?D>weQe6z<rpsZWIAE;LL0(>O^vtghEVA9h0h|sp1>L1aLeg5O3caM!BoPxW%Bq>JF`#WFCH7Ko$t7swhT5L}n(hkn!-G`(4XQ6i&wY!h<-=(VPpN##6U~o}Dc9>hbegsfhH9_KFP6}MybJ8Kh@2LWxQ?A0jw|XWz!v~MDbM`dbEeGizQT=gdnCblGU4!hm>{|y!Z0?oX^m)V!&zE7`3t9!wOl7LK;gLIu3^3;F0Z7o24|{Cj&KifvDI2r9i~;ybW_UYlA!#Ow9NAxz0d&VOqz{K3Kxi{-kwwvB;=D^{?@i<l)qL0Bcf*N4T)uaZ5MC)%?-X;K_#=6-FPL!IV+|c95maJqmO33KS!+1P|A*~tdQ?xQjTh~q%?Lf~n!mAYbjhSN4vr{m@%Y;LgB#%{;gRS3PVL<5a2<#ZhM5$<Z5TnU7k{N4fXg%!XQn#b?8Gt^`z^no!ma}Zn92<wK#AkZyoejti)haI{nP*;K;v)Fes0WF>Nz{l*C$-?fgRcw+f7!ufXLgwKqR2(#DrY3_Og|ZSn~J=;!Rc0d~LGr<A=3$u}pH#P5K0tw3!e%Fqab4Yr@@3w@@7@pf-2KpQHtR;wUD0rqZ=?CT_g%Q3JgSh6a2%DrsMAeJ78AR}Gt58GhA@nG99EF|1mr3LvRipOi+!9j)N#&p`h~O;iV6=$I{);J16y4BQ3^3*MeY&ug%4d|(I2z7yDUP<763hNgJ;?m+2j1=Qiq!ost8OR`h_eJAZQ8>vATe(g@{Ze5@HS&iU{rzTJVtL7d<SdV$m)eEx*xYMk=2a~5(RjKmU>a{&E_y-SQ)0c|Z=%Z%W*9~ZE{`<X+u%~E%{G<n()A(STs~uS%7GZ%L=RK3O0yeB_ov)Bu5y`w~a!K$h$5pTa)polu=_PRR565Xqv4zOZTb*qJ3f!;S?*bT+51DieGK<WedL4Dpbax%zRj0MtVY6pf&*A~4GM!cpArrISaRH2i)vn_jo}Hh0eqQBLm6NkMr`twBo!Swi-bvH1?S7nOFBegUm+(4r&C!#F6Is}lxA@O#oLFHNJr&#EYq&fxZ+OCoUG<5YiT^VfXh>kcseiQB?*C3q>FVw7fdYXVo$YH(L2y@tRIH;x!#Ti>pP0kL4#7*k>14ydeXP3KL!gQGf<DdM1DY^SQ{i5q-92-<>GrxeBtBand~%08Sjn(vBS`{i)S6z0%KcjWWvBEX03rrq@A}eClb9j;vcqqj!zAT&<TWlNVVYnrCF#D6<glvyk9Mbs<wI26r?U475!gMIdx+1$L3Uo~3mP^2hXdqr2m(Hy2?Cr>1%bNfTe7$v{XbAk0|XQR000O8DZZCodusS>*Bbx;byxrZ3IG5AWMOn+b7gccaCy~S{c__*a{pgXF$c#b&?YH~lGYa~bV}=$9ar{NF0JgVimbwc<WPhK0yF@Ut5tNbllRDzrGMQszyJibTJK&eQQdjL!F=@eclY$b^SqyvXd3B>nuqkD^FpOlRb*k5M9Hm+=Hac*RhUdvG1F0|;&7znT=|o9obS!!-aMVqnET!$4wL?TqW=58j=J=p7oGmj&Q+M*>Vi6lajd3krozcGF7i{AEGJQMuks?i&(%6AX6nsyqTlF(dnM_*bF!mU5v)@JN-1@sLM6{pu2xYVjbg3*Sg&-fjyl|R9Ola~Mpx>n6ZP#-nI_ZkQ2J%`qtQ>Auv^o0AYEy_MVJ-5I@Zo-QC7q{&()sF*U@~f!;Bu6$wX&(=0UVItr%qeZV^Z0sIa^BsUgh?(W6X<d69S3txlpMBy7^AN6Vr}$9H+BOUS;*E1LC`U?aqii2?>eyhdJRDM3qX_$$J8c$;aO_E5djV>Q?xyy%qZlAiH>wa1eZ^t}@Bt|FSo_gyuPb+{se6F@tv_P1OtbVe)?-OjoI7u!5lQD66!!5Qs$tQUpyMq#E2SLrgQ>1l6CeDC$u8BIXzP1NhNw^u4pRYbqusUxCjW2wA|h+PaO!4Jp1bXhExg#xd|d0)Mu?dIS|wHjD<=;e1&La58vwCE}AB+T<3*0vmb8?AI>rG4x>T`RA|j@MNO!h^JUmq>d@%$RVC)2Y969*$?KVD<(}9uOPs)BoS33Gt;F)#<CZ=`tG|@tM&=1Tt|wjgg@_xV%TSo|CW<Ee`~2%?#1lT89{FrL%jxDlc)$<EJ5UW|}PYBm$!nqG`1y$R8F(77=IZ{6rD&MFrtNC_*wh%5^f<06$3!nmn4|cbDMPY7xb0anN7fcVvkRBA)tDbb(CGioxP`PmR)dn~U^!u82lcFy~}BUl1OMGv1v4a(+qFS2LaI6F~{uLCyl|hwwwX<9rpy%dnt*p+Sb`Bv1v07VA_&G;=i~QOVNfLizX|q*KC^H_<DPX(kw(=rJLZCi2HKJ-%C{QBv&WI@V)M-=&o^P5c^9NF>8i%!}q7CYlF`h$&(cO+D%Iq|+!N1ww+E0s!8p`fiqzXp1VNjqK=T6_MnTf+^H0%%Ttq>-?9q*TGL`msdjqkTj^ChNKQVggxH(o+35bSC=}6k|fro#k3>UY6<1xQ72+R&+~SoIY3aq<!NG{)7(B~+CIIHqtVXJUoZZ0{zeVewU-c+(w02Y+;|d2i6>VOJjj4|v(p?mA#4#Ocm&QP8EHCSon8KLe)X0I82yd6RzJ(LtRl}w$;uC&gr7ul(S%>9pLEuH55X#|Ibn^H_y6PK&G}o>qD$gjwK^ioi?lL-ufble%7GMBMCkT^5V2bgy0pl5amW(?y(3F|7e7`EP11a&N$P2Wy}Y2l2|>bUl8C}|zxes;r=PFh4go9iE9*Nj!(4^af|RF0O@C*arE}4mxiT~|Tfxx4Zc}|hg86%RqRx-@2RrByRM?Ga3qFtP?3}%R?Yyy1Un_TrjDPjxCA#?DJl>mxMYzYX24mhl^F&MgVB3qsZ7+_zZe7#1_BwWl>vtr)gfSA>Tnis`fPqCcz6*F1DI*e*d3dLT@v;aOX&OrtcUc|dhi`b{xTEks-#Pp4>c?MN_8pEvR2KkgIo@n~vDx&Ez{bk27bQJ5(P|PAZ~3Hu`;f@a&gJ<pyr#9cL7D}n$;G5>bOW#^ep!oIHdtefXEwh9n_qd~*?D_)dGY3lk6GdA39%!93|=OCTUqd(ogGqD#+4uq>$BrTs&WW($DSHd*eiurF@Hmyvo(Vr?Lr(AwIIzwa?^dvbgRFGf9pfLVb*ABytLuaXqc0du`*pOvqT-#JN{|tDzS~;`?hx|>b)IvFfrlASh5;Exn_RYC-L;}I&2K?&{s&&>FhYYfg6K4;3F`W-6C%jgKKIeYO<d0vvVYU$sw#-@SA%V)O8Y#3*RW&A)s5sn?0ZbR^3*u18x<}RIP{HYE&>c&rRpL{EB8a<A@eVa8TxWk{N{X!%Y@3I01RozYuIE>cf9fd&Yg;gXhg=N*Ye^ifsXTE$}l-FpK_jK@zHcAf*qC-|73@cU53l?Hh1({5%dY;B4X4&9z<i?c2SV`zLG-KD7TYOwhs`WfRdG@P=#jC>MNqe?opI`0za-_PzH3_5%TbA4r&Co}mcLV>rH(CoAFdOLW0<;dLGzq5)_|6nsQqa3%uag`;$(gS$kNs_s<MQe0Qo{)V`eePY^J2#rFfE{`?si+mmSmF+fF9>EzMxIqj8#-#MYv70nGW!;gG8%F|84p%7NYnYRJ=89k8%3f*2{mcMr#i!yF!z4z!S}96#QaMuqCu4Y(Ep^4>P!8FKav+`RV#m&G<@Ugl)&oaI4{F@gKDE(1Cw1nycHAf0=0U~s*(Twh3t4Al7O@~<HaGU8!2#m>F#ubsPeME<P%`qM!lLAO3ZQaLxORELqS&lWQwP@fY%Xja%4+XzEHO^!bMo>_h9HacoivdI7Wy{LY~bhyH3&j7LIT|RQ!w5PSp(|Cdtp8;ZPy1_44b+3SWgnDEWDe}_op+Cvqot{Ay@{H96OQi$GcHPbd0<Ya1)4WG3CAFA-P8{tR8hX=WMMRD14Y`G=+f{6I9#imNPf!kO<^Ss@s%|OLp59Fu8-dCSiv!nWbx@J;xFzffMCM_3Ozgr-Ue`li-v6|1z6HoW9N_XSAD_&Cg|w`d+f?mxEb5Cv|~BMhg@2rk@uGivbU$Bz_L28;A<vy~h5+3^Z@A(b|vGaFYA6sGt~>fzR$Qx=JVGbV95<^p?f6_h+wj15i`)+QVYj=ZGt(IYm~kZ)mMA)W3z<q(>aADV87K3EmR2_atN~MNA1t`Zf{i9~_tJ;6(j>zkl>45|w{H_~-pQrWJVzWX;qh;}DRnM7EA{-RaXp7a-!*<<D=g&R^NMugB!pla36AWREC@FZAR@9<XR35npc_#njbZCY%%3Oz%zBf_o9Iv9!*zH0$rYytsIK6}<fUyMLFk>;X*6s&e3+sN?=Vq6%s;(X?rNgm_)pI7p3_<2#Ocr@9!=ssIUz8AC3Hm8iP#E0zY%RqtEmC^RY7DMc;FTcjC-J8PibN5ZEDZl~l`1Of#6Bmckz8Hi$7q>PG6xc26{2s!+z>E$WSQConOk5NIgN3ZTJP3u~Sz_^~aEEmmh_a3tA-Dt9V^Vt7wAv$X6GA<3Zm|8~h#Mke}F^N+^vCv&E2E4@Em1Q;%y00!lZUovydfGKDPm}E-SHq)upX9-i((8@WMI>pvJe(6^XK9ftvSMfqp*F;PRyi$BpLH>3H6Ia``H)zcb9l>ylg)LAzbCQRC4HD9nLzv#+YBcY9}Lh{c{V1yK>y2@*n>lm7SW{Vh9i*@n-2vQAQbngb-*mthtwkbc(i%nELD1p^q!QCG}bh>{loOvnEJ*BH25(rH!ze<$P7dCZ&!Ww)x%d`ZFluM=uwa#`!wIWiPJr?_5pHm8w?DbPTPkO3mzW~8eB-SJzda$H@r_In23Iz56hDryjZAM4SonNXBa^xV>SUxBYE>V!Q<@jX9JIB`<%cf)RZn_{gLn`x~W?PI%=n<I`26dI7FFU#d@U#bUhI-$gZ^3qml-jjf2+K!_72QOVdW?&B?u$YLid^Gec9WF{zrIoEe#K?}&sDNzaJv!l^0;K&NgPpf+U^<&!8Qls>E{k3gbX$uW`&rc};uOjuQem-FjDR!+f!p7=B|6mWCa7DXbov|aWdrjNi5?Qw%xm5y-usg0-1bcT)OlqOgWHu=b4!MLcHAuBbYv2xJq%^_`IHyKV=wc=otNNw&gJ=GY`{<$%mKp}|__ES8D5dgQV=KdmGJOv-;ubvi26KNSVZX%DMV;J%PM=)ezu{&_nhP?o;%6G_T%FHEl%8>4PngS_jGiK0)4qQ7REZInBv5YA$J%R_?0YBxx;SfnOo$$^BSn<=!TSeHg^8vUAp8|LpwTK#R0bjxs2^7>gPIKK`E^-R1l|A@K325tD*5_mYavS*du67enXw_7It((a2lVTRkqnsk%+x88ZcjQitXXM7Ru0n$SP6ySyfSdWGQXS+rTeKB;JCMMBC{B!A6cW&|AULZ0@gp_@YtgcYX&mBUj}HjI-Wml1KmVwxdnhRd*$?^!W#g0RFV{0$*#89B!AZ=%JZako@V2+gdu6=?xweU>;OQQrfguUE$sDTJ!w_VJ!5yT><plgmfv7;(N|v^5ZF;fg#z-UX@d*+3QVK*O1p(}x=cms!O90__fKW!jJ_o(q)@o5&znfSOy^J~Xx7j3{-eJx9JbeHFK5V4^fPt#}M_A?`V59z!eR6Emhrp|wsE}PT=UDK>o-*djWCYMbPV{^}S`_D~E|U~*lT*~-2(ptQ*-3i>NUYGpq8ptgC1OHs{F#Hr4Pu@c#eHhu%Q32bxr(^j$y8*F?#+=lh4*BTVpFPtyeeVTS&K^|P?U6!9IYOwgnO>DIjLJS8i#5M>ST*F>W))9<#;Vf5dXs4^}Q`TS#b>ULfOmRj2u?-nRHW}T6{F1^C2dGuf@G0h=@)gm!ur7y$EsWMn9qxx-#Sa0WYqaLiUezs@Xtu3c?|m+ijZ$e?){LN|t<VQX{L$M?y{II-d5Jc((ql%wwTWq;+n{Gsn{w&`)qH@yDWT@%BetO#GFi%#c;m`h}_|>dNFor>|boBIF+=X_og((O!^dHJrCS7!=N{*sMMH^O^^s_}h{<;8LkJCVwJbP-E*ROD{faWC7v$KN?iDfL2%5@0p%u<qE56qt*Bj*w&)j3LrSQ?A4ONH$p+87Ej3iAhFBPiA{jWN{s-LaAK(W%#Ww>-xIS%g`VgBCQS;P_<CZKGAnONJX+#d6p!9Ti>|GyHOazIjg3R4#!w+3&Gw1e>kUX^7(|<%Bho^rR!FRoi?hO@3Jx}&NW_(g%Xef{<gl?z4@kyaWMKa*TRDj39ygUkHKCIMM12x5(<X4O=}2}!_1YF8`xZkK#lUl=;Qpw^AAJgxElEbNQ3qx7jexa96Kwpoq$3?)yv#-#&Z#AInGIUp*v(Y4E95eC!voniup`cPZVr*~$4n2R@>E;At3_QQUo46qoTF?B;fthH9HQ0Bw5jc}cE~r{FW}B_o=()Ov#Yb<)#b%cLjxvvfcjuC9iQHmPl|pihj|U9xoGjqtHIaKz#9hx&)X^rSEcB)^mlkq(#GLF=j+8OVoxbYl@kdL8m1EKg@`N2R!2onuo_dv)qmAAwgk{LF_Zx@MKB|~p+!sC^3wp7f9?JJN^LS;t{2raQv@2IZ_3Gi@7G^p2=+*Cg9Ug>2Qw8`YBfz<bja^;kbyPrDO9D8CiQc}hceDPfl;9zqy$==II;z03>AAF=d2$?I*(=@M>kJ~?NyA<an4$*%(?J9DXi&`ya&qJrG^<~t(O@B5^^SR!+}i<`M^E4F}UEcI_jw2x4gy!c6MST#>c)o6MI7r+%hq>!KM&(l#=q5mDw`k09mRXsw(n&^=cy3%e;`3JQYgzf{FPsT1*@v6R*uL?i$9K4k!0qEtzBBL0`^jhJ3h0TZSd-vLUJt`&#N!Uk?IPn)>?CKE1gJUZ4MR{@VVQDiry}^8kG~lrr8n6JB`W8I+ee=&Y+=^0`*mJ$zhs)hpxSoe}$<as2R-o?bTnsVzC=Nj)T!boHb>mEN%NQ};Z5>VbX_tH;22JJUXhA!qIFNn!lGD(z{7k1cpW(%M#EZJfMDyd{!|vyS>tet0Ps5_AP*wys}|!eTr#K?28fCiGJ?Q!O>Ykb8>YP7o`AKe!&pO%+7ehXZZuo3hbK6%BXQh+sWqd5ySk>*aMszT-=$<&0XYnBUxl8FFFM$}MbSN5jXIPN9?UNeKqm$!;rlMNyCxm(-4uO}(ZEUiTQ3QM19j*SXZ0n7%9?aHU4I-<zHV&OGgA*a2Q9sItwTHCr>b#VI$?O_;KUb5A24g<+-`D}lhHEUC6dxA{Xv6!k$YcgF<~aarf;&>_T<{4^@VkSHh9SA+>!6+5DfVquYy#!M6#bIZuKRB4Y%7LxWe?*$qgU(kyNQMrw|-&TC%k``K#uW;3`xy*z59qVwLGG(dL=Nmxvte33qlvr{St}3&%N>P1XYDIdit3?3$-pbHZ71~^+X-eoEFB-yMFDGTFstyU;lA%HZgz>bCmffz}-R(T8htWoxM_$reXMPQj#kKc77|(DIgbT#>rNEPfat**`5kA5+`yfwefvN<NM6C&*_V&hd#FgdgblRiVo?Bf?ZOZ*UqE&Rb+{o_K!6{2e*WpU50~_a=i!po{qYjQv_V+tDD}V^nx_MO{nxEL?08V<T{hf;0$d_PC#}%G=1B?}_xQ6Q5;llTwivB$0rZ&PBquW|d4vr8#R5}fl8cXBvbH6y2eieH)JJut)irK9v5$CBXNrS<TBk~LFWkYc;4mzjgu$b<X6lm!3<-5X0Z<+pm8D)Yyr=FTG-wh3pT=iRDM?AG=qo@kjhb?bL1_|Y)j%YUu`S@^fX~K3#B~+^3MX11BGI4wV65lNd=GD#Rr26{YS&(6+zf)hboUT4wt#q<wHrILj;EeHMNfN7g8o)bs*Swrx-xBh)hc%ovwrr7ym1;0l>#SEW+k#g<st8PRyzs)7H&FcTZ#K7S^*ckduH_l(a>}5{y|g+S+~VUB3ngw~v}veS&X~7rrXic`Vh0P@720qyUo_N2y)wDGg$Zx!(AG*apU@!l#k2HB*{u$1!@DTlD6J}zlbSU@FZ8?$q<%t%s%OgC?({vv{?ML{_wwSNVq6Y%kyDm)1HMk3EaxL!=>Z*cO?wQBlzy7}Hc70IGTIIA3S6m+bkZB$_b$VDdf6Kcc6r=xzuz}ahx@zA=lVLbC27&2e~|8mkszSTFy;<bYr3B=M}FpA|N7V9*U8P-{{-FT!7<TuYY1zx?Hw2IId2U@xUe>$`KzM3#=R#l6XXhD0}1&bCV|H-`IvZsOc0(?bF+{O*8ICxDCm|F+ItFoJ2qb9o_q{+APWZ<23T;)3Bf-l0>G5WrYn=z?6idaeZEWU<B`Wq1T{2raXsML-57<v9rdj`6mA0cY~aL$^}E7fT=x!cI@kMUak8m&!ku5Pg3~B%b<C^5_JkZJTATh`QYy%PoqX++F1n=+b^g^QSjXBwgR&B-<*K#1XReuo5AoExOlpG!3g~DH>Z!jk>g4m+Z{F0{#}gXL)Q${2IcYVyDFNwL#Ux#`MSK0uTyJjYLJI_6e1_*4N2C5Y8y^n*7XIz@xmsJ31gJ07z|r(_-Px=N_F`RTli$#`&E#Bpr<rdC)AE89oG4_43Ff%HTi&JS8_c8|S1#x)n@Ea8e{!0s%e!_r%HLxc%0GO+y9BX*L|)HvXMGBn&2?+Ji{N!jggS)?ZpNvu9m)(EuRoMMn6yDwU)Gf9Ta7Nj-k9w<RZdRDEeY;9-&B7=O2n2Nu|g##;;ZAx@v-kRLwX6hfl#Uy#E04|QufNL3-sj;O6Lx^vmb{+B=PJp#0zE!1F&ICW=X$E4KrCuv+F9i?qKz+uNqZOosTURYtO(()ApjV8=<XL;H5-ufKNDjr3vH^S!?4rGXjwjl(HykEz`Xx_Oldn>;H<smO_uGCJzknmaELGq}uav#8Nt}?s0VOl}qRT#}+hf#bvqi1~yxY5?YWadg<VR`4GGo7HS^e^Cb=3ZQ-LV+=Zc7D%QXtnW4dc^|b=uq|aA}`1nYq*MvQ!TwwWaErGc$VHHkUShj^)=k|*#$X+0$>*x9%idRWf%qfgsW}{F(>0mF&bi@o>nW_j|TMMM^I^`ddf=r6&HVaoAP0_e5_k=oq^_Mg+P*!AXl}`wTQ6?@yNd%|lixZUWv+?aWbA<iB%S;uDhPC@dPn~uVvQZ3!0p^hy=BeT`2gMB@Y?D#3cUy^HVbUB2E<$rN10EEL$8-^mje8*HfkJRDuyZCCqLt_t?DGd*%qikDjbkWsKAdGsLz;#rlUg?M**=mau-C42X(N)XjwX5fj9S3i{U1^W4NV%%vZpDO>E0w=CpeaqyPfm!oyw8BIC!zYU)QhYlth<PAnN#FfcS)vkEg{ul9C3+J{tEl(NIpGP<-)^*0;2mk7M@_;gjB*qD8DbMJ@8d{-5{X4US&y*Zkpjh8Ns+PVtc*gIOax!pcqcgOW%y;Xh0k%u(PUmxHGi73~vUagXFF1=T`^=hH3C!f~u?l<TUyD48^fc)|Tlr7XUzh8uWUMXwMikyAZ}(A@IZju4X+I>YB|BK`zXbUQ0NOE?Y~X=i-kk=;g#$2s$N>T3z7Dc~Z)9`_E8zeJ(2^x@M^$ls|w2E=*fCyA6pLfH#9@YA!&`UDBvEEZ#zTJZ0uD?(6Pi0JA<MtPMLs#be~6@+m47AfZB$)$AJ&ISbK#%v_CU2ug?bjCg^p9*vMZ+HZS@yRVdPP9`Yjk8GQ*+*#k3XU?8GT#o>@&1>R!r|`BQoA{r=>Ho>P*@Z&_-HPF;0-?nQ=%_JS^oMwd}C;|MNJ^-A#M!5TsCZGL*!agV54FCTzhc{7omljzUM+u!%R|HfN!Ch8y)g}JV`n#e>Lbl9is50-$z+)zN}|HMAtj)zvxY4ia1a00do1`8+oC4XKJ}nq>M_Kaq=iNh3;3&Okody)L|DNe8`LPi)`?N?9|6Hbq|@PdPxG?Gl?N=JZnC0m#cuExUaMgO_Pt*3%)x+s*k9&o0rvs)<VjRT*b4F@Ua@4rlcl_hm;v~PNG~eYIY(g^Vc_J#=(|6=jMxk@)y=iAX<+6Er&f|g7Ti(Y7jK(P_K<(3-=i&|E4~9T`Xw6kC>`PyA5Eg>IEst2ph+3GujN(j2+~uXV!U$9ve`Rex7X>Sb!R}Le|;!K6JzNL3^P$UULqo`rd|oppg@w+s+!w)f%Td7`0gzuq^uW0XV<XmK%uV+X|5_ePs+t#UaWC8^s1(BpFpF?@mQ<cpb@SAn;J0vFOB{x@<JoyS8-Xrf1+8lQ=cQ^3(aziv2qN{?wRqRG)I>PKh5Kcl7fJWDk+~ZV%~7Qw&p+Yg-bq%B#<w^=em^K83OsHJi4SW;3QkeZ84#gFPXP1zf5h1kAHRFb`>TU_R5r`f*G?x_ryBtlRny6%blJ#$vt^V6?uZQ8RqX3mJaABrR<E`<o?t+@Z>@Ht(5LG>|!qYA(Vl%~!Y{xS8yK08mQ<1QY-O00;mnzL#C}*qwwL1^@tU4*&oO0001NWp-t3b1rasrB_*R+c*$@_pg{$A1ZAfCvnm~ILHD8dZ0iyDbj8i*q~5piMF|xNP(p6#zp@7&J1-qX}VWlVw2wt=lJGu6h#+uBMS!$Yf3QlKV|0CM#4rpH813WTPqDhyREbi;@o8Jun==uD7`#b)+(2iG6zROM#E_`fsZQ*jF1*Is<xv_Woril3VP@a{7N~<jdT<E&B+`V#^RZTRb2{wD3(%t@Y4C9r7`RjUdarmN7ENz^dyR+(dc5D{&98r`U9Lp9J#G3w^G>D*tFKUwDct!Lo~NiIG>Um{8bjkZU0SV>+XwNnYuv9?x3zJ{D$T(SK%xfefW5Nb@{e?*Vk1c;~l%O0}NDWlUm@xPv`fwCZmg!fz@j*C0WdG(39B;9Z%6nvrRKo6vEDpmUL6d<q~7=Qf)|;^-%)w1lr>na57-?Vsv?xUcCPF`eN`-@I=_M@r^}YAu%B+>AWfm5N?gh5IRSl!fN~+@6t{%8AE0;nFR5mO-Lp<r85cBlRi6f?W9dcudZMIe)(_n!)7&pJfATsj4p0rhcO@m<yLIbS;&M2Z`E>%<Qk1~xd4T6sdE{NWHti)iyB%V90Q&!e+y=TzTE<{3m=ELe?^s5q0p@cmzi37moUXhla;=<8s^3nv6w8SkE4K$k_0gA!;3~$`X~Si&UWI}X!Hc$OM5`RL1}Ufrm1~Zd#o~M{N@E#fj~l7cj!C{ky$e!xKqp0s2ngis6Gz?8i$lP^q@pFR9K`2gIG@REiFn32fs9>3~PDox+t6+ZcYPWp{(;`64D(0x3W}PL4}$s51T2Yu*k10MG@<Gp}xv|794Q+jJHA&cecu}NQ0A|Te++-_~-yAe+Hszz7@BVQOlEWA$hx$=n~By=S?zhk%2#qy;tfP@_2*oBpQIJ`U7^*2L|`p55jfd82a0`l!IaW-J(Z@eo<G9deA}!K(2L0Jy!KSwyVQ|)<HRUIBF;idC*zJ9LqP{Bm9m-p1%9_{l&Ww`F+b<Rd-a8b73X$o4^n#C9;V5K_I|cAc+f=aMaJeF-=txEmJQna^J;b43%+;hKoxn?dNYq;bdR1pT0M7kg?x(>CZDbK0G?SM16M?cuDMqQaMM>fLZ=Ue1RB?jSvahQtP!gTYbhv<QMiIhxm<fE1X%C%$0ycxI#L@yAt_=oyKE#nPUyP1iKEKInYTCcI^SlP0_pKFFXdup|;QmX7xmQS-QA!lm0d+pygK|$Kq!FnT6H_4`SG+xL2&%4Q+hzX&nA_N)Wdh0=RL<8)`UowD0WT@y6zx-Dk8yX&-ZY+9bVZtYi5Io*o)Hx^2B|iS*D}w6hgIhvSEOx1{%Y*lF>!p-(YQkqY^+sXukz8ohi9v7lkg3<HBqBx>RjQ?)HkH|B6~GsXZu?aomgWtj$kWlfEgCP99r10^iYv5hID7gOwe*RnE}KBKjnz^Uo5<NL7EY{l(AS&&-hbeWE5tl{wMgCmGi>ltR4$uXu>V@b5pCDApfdAM=3G#X6ayY``eJQ57&U^9?*Nx!-bSDS$?O;(~1_`R9f^*|R5yt%jVFrNZ*LRPze&}a2!w_d8uCsgy)Tf$Im;FFMvZ9AB(Tv9x_Dr+aOZ$ONr%GhW4Y&FJH90oa^e=p*Mi9#&GK@X1}`rgt0ValjI4)zk>9Rjfy9rd_0$>tEkW}E3Yka0(j<K+J_;2Ctw<)dU^<u}pR&??gG_z~4$q-o?ZhA;7`@pT_NZjcFYx4jVYi&{#@v{sc2D-YiNw;hW06jPKRD0`H}Z7>?K6BI+)$KfYKc$05pVcbQ_ryPKDYL+1~C|sO0GdCbI;c8JZ<lc?Novgi??%klKN?3p1HQ~XINEb>JKi(ksw9y%>q7QpFfpx9<e;dHPHqa<a+J;OE=H8BNw)8`dR{rJ(L4160n$S;#?Mh{<&=~t#ZGS@0Yi!IJ9Pu>V&`$oGKAJ$kzG`W{_C2GmLr?0cFn?IB_kR`)V8@-No2X4w^!Wj7x(5q+{toP9$e+^=&#qv3aSuEi{RL1<0|XQR000O8=YE4-8z2khf(ZZsS{DES3;+NCWq5EfUuAY-Y%XwlrC4c?+sG09u3u3h5P<Yb)Zrsp#dNak^#%bZYh!1VwV^0Pi)=~s@Cut6NuHVf_PpwD9+GEfZNxAzVzauASFft8={U}1EjE%SB(Fuf6LnJLbJ`Yr+RHShxS-2qbMd!#q@tpdij*uxC2C3aR#H?IrP9B4N>-GLl}u&)=fU7-DPl!gIxcqgSRTsBSie*LM^)tHuB#$5(*Cy2QjbI)Yc;U2OKUZj*-FN7l5Z64tE8@FPOIa96@{N<RfK9=)P8yN2ZIZ(mr9r~u~<OG1|g8BjEiDZNf}d=3Z>w_8yArpXXz*_VyWums7yufXEEZ6ICOgE%?CHmzQ|<m%qcH&d22*(BcXO8y{+W66e(Q0&3CaJlGBrn;lGmcEg-5B$g;#86&2k$>MAKAHofx)KVkt&sw1tFw1(sL7W=kE8k1`*)2o15I}Qbu;vuEkkYpYC9wjwimqk@8`uXi^`tBdEsaOw)M#Sih7@ax2b9K<H>&hbyxz3qhEb&;@>Q8zTtVmJu+Dgu0OI*tl!WkiXlop#r)k(y-a&(Ll{<EeeW8(Bu<?gqlCP69_X$s9mbtRxXrY-nD`(lR>!Ki&wZy~lt*4Mift{W~W&mX)^V*s*BashbEDnKzAaK=s#6jfK+D4bap@zHS6(|L!#pswY!jQs%vH1VGU$f!tiTBk`lq^Uo_0*JFl>Zua>74-S^D?9h!7ZVd6vpZ3Q|AOMAG9(!y+Z<;mL5WHtVKtb@@q+RGwal-_mr<1f-*I`Yx9||_n!M~2csp<$XOLu^K{&htU6gE|xk8%Xg&H(J^IcXRNhr$8!Qj`oe}D56oL@LhJBLYV5W+7*Q~uR~g$JghvmBi7vyA1Rmb5+Li#Pv#a{=+2M(La!!^Eej`rGwcySrVQ_S|b1pE-Af!624v61&JXtz}3@)E=W)7I?_z2Byuc#gT%5rpw{U^JJ-|6VONIE;f03mFtZcpuj8`rTnjw^{(Rl7ov8ZT;z_Y-|drJ!5HgU%!l+7z**8Oc45K4hcsV$zS?E3N8e~7JvozwnR|o>J)7FZnB3OYC#{oS2SpeqE(3w^gXv^4LBQx<!NdXs+Ax)E{e1iU_n>}JqY^|(Nsd+mdd<m&q9F=*NZZ8o>4#*!mX*vSkQq)Sv1yErysntMNR;%Ml^W5{DaXs~7*NVfUno&k;>fOQEWKfW_1LVM`16g~gbIs`%txdGJwC*`%fT5b0U1pNW`SN=aYhy<#cQNAgvVT^8|mg=m(m1MP~~$t8(AqAm@%+NulehBvTLy8B^?*Z(q{9emPva0jA>t#rOabjy9Du}-sGKRRM;?G#D*>sp$jCbbXN#r=0EqmhhKmD2Yzp}js}a?8m@(^-GfejIt$R7hO`fr$jVd(OskFomm-r?tUhutx|W<Dqk>%Yqny5f{RSjWXJdDkd$;@Bf6w5FD$;ATVNINi(f2?8^>WT9UXjPjG_x$pcePaK6sU_T+UkY(z*#@}IE+<MxxIuRU?HxLr3{ROj{E7%p!MOAjmO6}UbY(%zS4#B!SgtY4KUo685_bWAs;l-NdK0tOO)rO&luXu-M0?#sjA%fzS@dXF1Qa>@;^Hq2P)iDA`X73cG9x;Y>(?bEL)Uy7h+i_nSa5VaTog`tzaXqg6WVlaR?KXYB1w=z(;kca9T&(aGeJZYQM-g;l4=M(l)bP&kGEeIg^-VQCjdx<@SgUi`qx+mD?4`Cv1ODe?j!$(5hX<e%&FBw|VZbcey?bah{peI>Z62R0x{mAU=jnwUCF0TDhNw^nqcBcX~@;P9JW8m!1W@Uw)dt+$(30$XU$Y(~~DO>$la$DSsuRtG%fDA=m=t*A39Vs%7a~7)~2AI#Mm7t?T)^;o&bz5j<fIX_CBn*4Fasv}(@^meZty=Q>YSfOEpay*CZeFyhd%sAJ5;pWN5yw7y=-N{CJwm?<EFLW~sd$UQX4@_Ma~dv1x*?%1yEX#`$WjOM}r1$#EoWICh){0T(HpY_aDyKU32jRrh0wMC=|^#rLwv0fjTGY9x_Fq<bR;4wR(>KG3&Je8vtwj6eKAE&+}j7!qtVqbN@WcFA(c}>3yDCxo<YNVUIEi&EHvt<`4?4!p+=D>gY1z>}PfQ{7*-)@dhtO>v#4|x){KII{fcxb|*<Q@%ay=GQ1?_ScZnNxuOs9Wu2yW;I@hv<e4&7aQH9gjxAjTWBI;yWHXf}2w%dYuckptaniy)<L0=bTrF8MZiQ8kr`4h@(A)|1T%n%ZR?A-0)#)kODpY+4|1uow{toxYEk%$4<B@J)WUMbIVh%y)bI<hs`y@V3@?rzC~i#gZ{$=lBjXX_t$2p*YknXQ!O0a17b(dbdE9O==*7+Fg?`*bChc@vm05vkWV1Zhf5OGC)#+Ey-BiZvuR;BEY0i3Uh=towysT@yQJ4nzbuDf&&S+;>oF(cLf;!OD#h~PHku6#pu9D)ur4pXuI!-Q7D{%a?@P2jtgGSHzw#ik*LF20%_InUcg^<%WWwq108_M!bKER$qPeazoDc!ub8WF{b5}!(PIIo~_wLS=u_{bfJ!RRKDC?=x0$qQan$go(>$NE+{|SD5xHh<Pwb(DNP)XC}eW;lP>;ALuz82hQV~eZh9l1C9-nM8~mUkXv13>yiKy$b?b9>vm7M+Rv!}<DPzABU^5E}-&oPC+gy|!RRk;l4%jxFJG&dGK7%YnZ8;-E#H_wN;7-#zZ@Aleic^F1xYxX|6)yZf}Q?T6}{|6z8oF|*5d@pzJqhw9OGwe~B@NmiNxxp#Z}tWIw@qC5NL&pr82<2_!yy=*(hHDF9r>VKj*4j&*>Cv?uD&smU(ByXl%!Shn{dBy*(+U)pC%{zXo>=+|pFpfiE-?`3cRN+PqZ|pTSaC#pxod-7=0D9ZZmw>HI%fPW~b9%|TU-dtQKCF>xk@o#i$tF$8(Ml*eDn%V_r!Pjc*|SDNwc&vSigdKBO4%6gSF}KXS@MzE*e!6mby>u>FM(>Iu(jU$AB)7kV{bvr6L*1l9u@q#FK~ACdh|!fPBuvNgDUh-9Z)ko>g0az(usmtmxPwI#;qyj+;H7&Jm1rOko5EN*!cIG?V*!;bhZG`P?BND(@+@datcFcT^Krsc7}q3{{c`-0|XQR000O8`KFj%Gr1xCiX;F4SZe?P4FCWDaA<FCWnXM>Z)+}ad9{7(a@$sx?teYS9(Hv#5Ysg8qLe6APRHr?v^(~(H77NrQYjz_k!X<s8vso)DbJ7d1aWL1$0v@vlgVjcUSR&8m(c(7B(uJ?_69aUP*!?oR3?ebzO23OYwe3`wc5R9nkY{#mcv;vQj2MnMk)yD%L`R74^l4;qEJPrC^L;hUnQg1_d|L;RwL9+r@o5)2}-3?FXel0vG`4*8#@icu^+2dw49CA6xHY<3eBUjKWpsld@)_`TebMHN_;=j%_itQ_Pv?zI#G_NMqWHtt00}KI9gH%1WXi%ew@?+XyA{0)Cvf`k+;AQ@I09X4+#`{f$l>8Jmq%qYUt5(yhN2*w4$qp7pHDr4VURo6wcPFwR>i&rm+`<K{z1{c@qNEiwQ5w(bPcvA(x8iD^}fR^Nb6urqRq7q$CY>hysL>9LEl~dXl8eu^*<5Q}4__krBHp0F5TGzgDNQH~00(37OGc&HOaQz<0*6w<1!7>JQ#zGLu5lG9^;2)$jdb?61^mL@jgQ$uefl(I^r{Z~`9~|JYynL?foAhL(sj^M?K`Au<upWVpKXRTPg2=Yr2*G95<CSPIDKGfc_2>pO`MKlQy4y(e-nlavS>Q4KsNZV8epkyEo&2`QgGP~(UY9;7aDj-tQ$>_+3EA3nVCU=#<7G`X=@)2Kr{XMR1IMbTMfu@(SM#sSfJnKu5kn4q@$72$P6NbyDl#nksxa3`uLFWsrtYCFMv5yh#R%%Y*W4kB|ECFV-dVeXQ3va@p<6MpX9zN7TR+u)VD{CrBJ(wCo6?>jrczjgnXI-mv{3oo5E2+WY^?3jCRnBdnrIXMkx{>h2!QVlBa)GnT1Jh^zQE?!+czWCe4PwL|7#fyt)7eA<rxAg4g#Zz_h)5V*M$LiuWz4*V1%0Hv~e?yIT7vIy(Ur^%N#kVN>`r;*Cpp7?*YCooncX;w0T|QSAKhiT@;{|p14DG(*n`ak)r4N<;hHm~3>OQ5`U!d$edO=T~Q0rWRUnpvlt3T%6UjpLqxSf}%{I`prr6Yh#z`nqHT>nhtdJ2f%(&ckpzM$eyOo4X{$WwIsBSH3z`h2Hq%qdFM7&tUcgZnG>`;u<C;ye0zEghh5?%;bW@}nv6?QiIp?tubs;Nm;Q*n5k%9@G5`YMh711d+=(^z1DL{E7i)YCNS^0GCPim?3-vtUX5?pxR%h$2a`)9XezT=%1%VC|&s#)nPi(*Toa1yLbjVJ!fctz$h^gLWE*kzGl#$2~D3dgAhwFvMnq<X54)z1bE7&zQJg}5z2p0{k%Yn-w@tj8H)W3z!g*QmBHFurtLfF;e}lO#6x~;3cO&F{ToQ|Ef~Tu5peSk4Wj%LfbqABZ-sZ5MPCpSe^ShJKcf0;A-e?~gN+shw>+3{HK`agZ{<STdI}&Pqsg}-BEtTE!MLBx7{8%nkgOb0FNDR=?h`5Vn$Y$a6n!I1|C(B5@;)<w|41-C5n20L7?qm_LLMvK;#=m-AB2uS3p+l$_}@&xr-HRNN{ED?Cv-uNf2N<;f-uI#_YBk<0`8?S$8)@X%{XQr|0@geb3^B!(Ub`AD|z;cZeHQy4K?-{;D}OT>HVIO|B_Y53pDo~a{(&m7<$EZ9;4Ntc~C&e3mMT9CI#yX=%VK=$(k)*N}cC2&P-^(VQMj7p#D=s!M|~Bmf%;yFW*ZOq7hyyR$xB~j-G3gW*K30LN)#*!l}9A8+!di&21!$S&%yJ&aKZ`+rmT*eX>{~8PjArpTlCtenJ*$?0X5>*H}#>GSJg#1xqp~Bd+Mhn(WyqSoq{xsd*4CQ?g-cv{0?4TFkr=-8~GFAceVnNZ!w6NzEy5?tKN*IfSjG-ok{;lQ>mL8ja4>${)jilUGGnElJm8^E1q+%QT7ua+(0bav?U2EZ-^hLSD?+BUi#prm(Rq-#?@3F|1#*h|%JTTtFJyD4Nau5ql?zN3EYy88VZ>Vu3<r`l(DvBaQus0U=}=4x@9td6<y56A;jF7|C}TvWr6fo(3bp^pJ)Z<*<?uK)xrOGj+P0&6K|g67mAc3G@;;BIE+hsQQ%riy3{$1DQnLjC=<#r9Q}Ipe9E&Msh0Vz~>r%90tHp5vhP|jF@~N?~J_>qFDfsg2uHbf8`Y5t$mLi5^j#%J@$zR8{|ojV<J@s?TYA2RHV;YFir>^a7c#U1c)Is|0mxg7j@=OChS^G*6bvm!4V_ehv1cUG$F5JO5OP31Y-`#LnCLJdWt6Gk`jA)>5{rXWlxkEAuknulEapgJ4EgnvDGL@*D3@)2oOR96(AI1bQ!2|L@vmfhB^t^ua2q6@_ZT7=%N%}_QE5UjmG3LfAtldYBWn!^5N1askbDzhJ9q^gAZbf5QwHTa;ga@Bl1yV4~{#Ln8r&EI5Cn>cWbaH^^?X+5{5u-$f1V6=P&0(x&_ce4sZtSB1%978bL~K5do0Kks8gs1k90;6GaR-4hT^(kxQ)zdo(n194#q*aQC0?|Mu1c7S(&q0g%;ODaqewBxOU$!0nI*HX$!s{d2TDTn>HpDRIR-Ndpqw2h$}x(=1+J1ZO0&<G@olNfL<>zwl;rjKTkec<D2eg+*|t{wbv1Ns`n(|D1eeb#vy;*D83xP27isrs^;_JEX4vNR83h|0ki+_rF?aLznS?5>q4)hQY{FpZF9g5##-jWkl$`6NG2}_;#ocy?8=0`Y&GWS%d!c=KVj=h>skn)2gdZhd#R$w>a%iyRO=uF249dYp_>Wt-TJu26$kV$F0-q(JTIN{Vu&WUtE8;N$>O*Kgi2-eR_j`Qn`nE^2KHQsHea1z!Y}t85RhF0lnvsj9>uZ<x3htZ~BWzKuyR;An4L{mxkT#Z@~ciA9R5M2BJp=dUV?xNc}d-0%)n<=B}Igl0oeDG59@hg!}IUd-S3D$2)g!|L*sPLW*_|t>`aq3$5^n8)^X%{l%{f<pq{<6BrGXi-Fst7khxD+1=Jax0}&GIHIRVCxZbv=BuiSoIBALP|@APyXO0WDU{a0VDO-gW(cZ*e+)^pg{ol8=57Tf$2&KF``cTe3u>7jAi1Cw)WbLjy{zJH3m?7(xxk^s2?7`H_ZSe(gDsG+)$U}qSwIAe7B$q}#Rs=Sdnz$#5=1AT-TnL!n&#_AJ3BjL|5R~kmN@P{<BeiRhho^}%!})4NRhtF!MEZ<k|~*ztv7+W3F0}ga>q*p1oD2;KnRNFf>TxFsx>mWDclGFU_T=gg^URhgh;ZEK$3#uAdbQYsSKxf=kDD<NR3*ZU~}tPsQITT2py?ZYcy_<E>CU{5OEZYuP3D7d_205#G@N?GCem)qu#(kYJ>yR^(hhwK!s^@=p{bKuM2lyE!Zm>17?PihBD?y3p_$#-N2Vq0BB6me9%bK)0*o($~q$Ni$=)Z9fil-NQg$9S}>fSkbyWqNyz%1Oc|*s8voo3wO3hY&N}(hB8fi_KtTZq@N=gOMveqBzuRDgA=&_jAC`LOXIJYEkBJeGMT+^#5BF_zqR44V$e^vssLpSllclKT`4GvsS^S8E%{(AW8%}C&){HRBk!HMOP`EbrYx~qILF<Qf<%dEYvewHuEZ5MIfsUM+7f$NrYr<ivlRf{+&m~2ks%E3nrcN@k5$sT5jS(XZr(kp=ZbxWX@N(v_Vfv*fa<d)N8~ItzY2vEu3Tk2QojWAegl&hxa9tx}Xkd$Y>5)+h;33Q0G~nQ*>xED4<K<E7__&UCj@rj=1!hoRV`VXoNlcs=z=i}PL7ihHEG5_i$;XMyO*i6R)1x)hPEvo4D3g7~sV7d%V*GBVMOLgKsK>@=8j)v9a*tu7Yjtp-KwR?lh;43t?lK3Tpf7@C;ya-hcq)$u1U$!89}(Hwy&O@iq(KV9562FL6pq!`QM<|JwFwgh)5kyby9<3x3jNrk#6}mbLKhfD?N>E*O|2Nt72_m1E{uj4R7P{OqJk)H7d1WEgU`FrRI8CrWPP+k(bZA&xDh1dU;@WW+Fl*)?_X~n=S{~*qbB~?StWWnfHrR^DX>M-NP~3dJ8tEmyV6I}7<mhF4rj!z<nRgmjF7H&0uql^T}|t#oU_lN$=xEXKp?tO=O{!WDil1$84dLXM>yb;Wa=$Q35)~s{9`IjaqDt~(&Vm_Q?9zbUrRO}u^bxoR^IwUo%v5v$xaVv%Q*JOP)FnsLtzE88R?Up`3OwH1f;Jm(zkN8H0t}QM%bw?wo*4#FmJ4aaXLk1zMHa4XN*FHK2TGa-Z`cyJ;=(@^(j7r&z{9Z6Li9qeNQKbg!C9uBay%XaO4|s0^RO*Vg_Wt%mAUcu1@+kKDmA8_UE^5-p{)j6}up3qrX`?dkti6zP^l!q$mZ$PVN5hJ|S~s+OS2`cHwPre!~^b{qAGe8UtByvNuiwk8eflHWAbid2T2ovNPpp8oT_^s;xz0#1Do9-4Of&`kV@3PWjDwT|vzQ>}42`+|3<mAOf|q+j9xeAV9N0&}EdlPR;3&=2cqNH8i=X%CsP<7Huk#4=?ZhzyWk(d~&8bC-uVs=*LrSmezPah1L_1)>B!I7U*1@|L7%WGUt=bqlkX=WLG9zb7PZ)z;`V2f?_fbFc?W0fFR?#(lnXcWB~uDk5y~Gz?S8fyM!`ofqz`ENLD(V+-Ts-8MzIgl)!?_oMxwiR2}H5&=Ch2gr>hyhUvJ@#kR@JT=UyVv#VS2iYzqwa*K#ykY+x+bNk-Oom-zBp4>;g26hIk#=ofk;oW;DpWHn>y!%HjDqynsO7-vGJ-m5%>x5!at82TuX1KZW6PBqn^1_E6+yGMd!eNFx<c;nOuN~0%+!c+whQ={$l{2KpgRz?tUG&7~<Rlt~B>nBf6+fo|p0~JP0^(HYRu}K0j?`gv<{vb3e!YtnQGncEh%_73Z!}OJwu9Mt9HmGRlFtllGmC69F(to_6fOcG@`3&H6j`!#3Z()^@_=;t#{>-_?7V65DK&jSx<#@gWNvd(z{ryWNF|^U+eJ5-Q-TFOpP6c^aMapA76h?U08C!Ec4`;j)YM1BsQ9W~yc5r21oNM0zo5_xJOqJfMICGz6~C8vj>F?y<vnwoAj8@f8gLygKtc^6!wHl4KyI>!TrAV*XjWcqk~|ni9DSV|YLB8BYfkcNgK&JnWivwGB!z@TT(nG?-pP7Sjymw*K^?+tU<OF`6_RgrFFqq)_q~|d20TE`2k~e|fO>HpL1RVB#Lsx)tj-8S$M7p`OI1T#2%5MxT%bMtB7u!x3PHzQAe#I5MPj&ioEvEN|H-PfT2=tSo**}EMb-_LgChreywPrx?n;CZ@?>|g^$Fc1+0$PBu(1o}nZL>!EmX+6I@XkCVhDv-0<=HNz!pqwgWK+Xuh4nZe${Ok-nFceG+ITVJD0q(o9q<c^xGA+3L=R=DLbettKaQi0`=xtuY^G6pd5dY=^zh)I&M*OjC0$DPMt<`z@r72fx7{mxB*V1-K{Rw8|WbzI5)s!#<s~@=pWtZt(hA^m5s(dgDNevm!pJ*sEVZwQF=Dwv$13k^@Bm7Si^>AqpWW7YAg@g-p26-zV2;hkmg`JU%d~M3iV(Ue(Rw3ir@^c_Nx0{#3a6rj72nCPe`3tfY#a$S`izUA;Z`VM53fz6K65iredj`gWOVlfsCibp5z%8))!&Tl|MV(S7H*)A}gLGtSgR>6JCdvMqwh0wZ@a&NQ{lIYdqE5{{%dUc5Wi!xtKQKRB|0j5uNcw5t1HNaZ^tlazCu;*ulKctpz7P+WS~XBy*ZFgj|JC51jo%D|Lmr6kvW?j4V%UUz_Gd)igOr|7gGTxKA!tvps&4&l{yHi1=2QLLBYoWy6F2DTS_Yb+@jo7C2;Sv6l8JPhx+R5^OUlA@O3nO%xT)lOpjVb>(G?UlLq>c~<aCkQ=gH@XQyYM*4XhY<89vZcusJz*ZI<2=|y!%uuq}4{Vk%_ESzWjbb<@u}`>hw;2LB4tp|?4U?c%fer`)SMw%cA8(8oEwy@R%7MQZAd6vIb}dX~Y$SY(Nt9lZjY1s}8~3OsrH;1_A}oP!Tz$5(%R2Lgxd!+STP!E!kuX(Vd1<FHi|nfBQ8=;5QNu<aA<nZb7M=PcP{Uwi7H`V>Q<kuNJdy?|qNR{-?CKoF;Mmn1Q%nFft(-wFvT$1uDzYfs5Lv>yARf8QB7Py~+fmh$nJ`9Gp&A4{on9v4r>xaz2(3n^SE!3|aD17rkRNLoUJ|xxq(vCFi?&e`928`dZ64u%S{CX8t!;_Sd(z@v9n{#f%NknIScQDm<~(cl1294#$*NME)GRb@MFwq=!YvV0aU_I*1EsaT#mBp%Z?xf3dTlhvLk`xtT-QsfnXfI2AS%5x$OVyAM70{<7062pnt4<rHgKvRF0oJ}MckCdOD0Y-ffT!X$4C1`&cp;cp>4l3-~)wxCv++iKcLIqA^^-{<xp}{{!Li9g)^w_cFtq$9G6XH3lq<K?xUJvpMte*^|a()W+2FE0-Yq1#afxfOt<JX+fI2z#-y3wwx(6}01IJjIZEZI)KJ0BrB>SPl1{0!Whkg1y&xD(nl-_E{rutwYF;KQ>e?rn`r0SaCZ~EXsM!4Hx4uAo54;%%)z^E?U*q?;{2o^~Kjk3XqC*?YC8URvZhKEM<Wij^ijBV7TJ5x&xxi?8bd9^QYiXumqCbv_?PTr27Uh*e(b~0HqS8CbSAZDDS=OpqZnK?P5r=X$jS`=isK?PvudEm56z#E3hH*^1qaOMJ#RF)O(^Sb>u*iMpWH~f`H2XZr)o>z?*Ww3rBw$n=tzc+%r4NyD;f)Wx=#h*uw=HiigUo9g80x8)@a$=ll7{ie4RyGRj5EJX{P;K6(SfD#yrYBS;7|P#rUUyj{p|BJH*cfhO%8f7L>TEk68_liJ(+rAG&=uJg#h4`X^_&$M@XmY*`TG&G?2a6U<R`a2#T-hNMQX531@qYhtV8llMJi6)|&%Ywl9DSpmJaZ6RivPZ5_ZW9P+sE2#2+z0)U$TGcPi@j>#=_)^;mxx^2s^Q5}xzMr&eRn2<a@@n`yKk|W_}C9atgMvF4ma%sr)C)lGdyJ{TfE!kBgYbyh6rCDH|XtYd}GY{f8iv5z_$1KM6R&mr+MeCtfNdWEW_BsbN1SIfW9GHZ%n+2{F3*fe2D3ST=r2*T7`G*6o!LNXHhdZE}bM>)m%9x030}Iz>YT)f=js6v=vvnT5BTk7Wr~AB0SL7PW(e+Sfg-fCAS;;G|%0pqUt}PQ9JQ|s1qDR;CqigxBPaXxeI+Bt;vmKfZ+2ciPCTGQ?%<FXWJhn-RSgu@*ByZa-+E(3J$)G|K8DeOJ50nU%P`JeLTba?|fJ9MGc4@+z>9Xn)*EUP=qqZrLhmW}-DZAA&bF{O;eu8H`Ay~q`Z4TK<CWk6p7}#rOi!%PxWG;2ID~lhq_BV0gFS$;}RT52je92-Fi>woG!IQ{ko!#1HZMkdt-5CHhB&ue>=r9XF4^@`Ewow);P?w!WD|VHy7e<0ri1g{xNC#aBPB}4QEVJ2VNOt){wdC!S0S6B-ld!@5hPBRCv(VFztUS!tZ1zT|-Y-Y2#@U5;;{*u#0qKgz+1#shSLB}?7g&2?+NN%Ie9g3s2|J7<EOCkL0gEeIY=vD`xRuAY0;+HiwFf9bw)CAOy4b>DDCTv~_-us$me&&N50(pCfR%D3rREGu>~O!G=Rxv>MJscRGrZaEw{+;GbvBGPlWzzUQ3Rc?j@?b+pEF!S$GL$~ue#})DA#BfNy6zbDCSEVoKrg<7Phb#jQ;2DrR^6z?@pff)2{dClg%80UVPHxRoOjV^mtQ8RRKpAyE$7>SS>e|MX%XKuc^Ia99e`^Pwn#l-h)zR2l}+rZ#Ik5yM}WFj!sv%Ui<pd{@0x1CDoE$*Ba1SUg~@>4j#^<F()7yVD8f8%tl?AxBQTwxs@?-yJ?Tba&D?4P7aMt_)w5di9WZ9XPwRQwiITol&eFs66@&OI#+kaY+L&m=Gp9&<VK!ttz&?#sWxU0gFPXg(`vO%PMW9lmL<o)k{df0M_2tUq2{bOqvmRRVqVato!qN%oOa8ZD5II|t~T0lTMId~+WE{QpJqE3^si_}I9YThGt%3VL3ywFD9`R^c@w=VQWD0cMJrU6)Uh`!%}&*2lR7+UUPV(}KPh|N#r!&v91q|sPahe;OKjI_9Idd1MSV$Kd}$U;Hq?D~#CVB|tg+<%P>U>JJ)s5&5bWr$s}r!SH<J|)0YI&?d<ogd(Nu<Rt~dbaM-leb@zpe1)Yu7GF}^|)LYBtu^IX<M7sJ5mOxs(6ztYZ`+m6pPELO<Mo4^hzq-qkayIRljauzXlr8O;5ZeSIYI+n9;(ui5X^0FAz>R5@wl1n03X37h@Y+CXU7;NU1?aHHFoX^OWSu>lD$vP`8AKmDNfb4VxI*Z79`&u!31})by8hf(Qv|cQR7OfPlO(J2EoI=o$;v8m=JS3bMjfqiA8%vLjVzPrM5uc*G+soBtjj}aDsUX?0MAj_VsdrIGP*0afS($a$RXl6aK~mvmY^3gr+}W|Y6C-c+x3g#h)z!BubV__$H3j#}=ih7=X~XLXt}x9usAS9caL(2qL+u4is=dUUkJSJBcU6&tClBY*A8G~8ZCdVarC3<J>*$`ZVMAH9rV$l)sU_N&{oI0NCaB35GcnE0`xHPmrkj^z8h@-*J4LaBB#PnNB8jc$Hc@Of{~KiyR1kEOWU`3A0s<LaYeKNMq1~{j<XY*$FXNX@OCWt|scbhl^}R%u6>AD?`Oo0pKEYHy!(>Cux(8iX^0%dM3rr1bUC8%dVa{h1&C1R}KK+tS%yea9=8!r#E(VNRD_(UjrZ|zaTQQL{%$QatWZK)fw#e&3kBZoRDB69vv4n(Gl%Z753f8mba%DOXt;HjmYhcgLRE_Sk>B7t8xgZ|4OEb8Fa@nfJo7tkFO65{ggS{>8x2!169q<-Mw8q+(O&*WH!Fon67q~eFjiY63p~F!)Zwqgl8P9UY^u375k}wd!|Np<<m1MAoEDRZ#Mp-tSW<^wCN)rn(4909R0rv25+N~_N!%G6T+oipJrQEW2{R>Rd=6aC-9$rCL?d`mhF>bg0U&pw8jt<_(x$koTL>KSaPjyH)^y18jjTx3{A(*r0O!*kMEGb&G$g7TNO%H3(5!Yn}mWu^$Lu*-KDS^H=QKH#I0jRTlI>B?))ZSjWkp$wnc&CC>Y%kDAs@)5cQUNC{dx+jcYoeLE*Qo^a%osF4gK2))bd5z`-M||}7;B6_?EzT$OQ*~EF!X|%U}+IY*k!90!HCZz(bIafh|iEQCjqhsS3!z6dxj$_#yI~&pXevE!09xI$B9X7m(TTElE%RlFphAENU1i};@nyxib);bhZxBQFiicbe{JnGv7tYkM0OkMru2jTh_WHpqdt}~&fdYs*>QG&An&|KGy8NoJJsuQzVdm(`5*7y`W+bv*#t=)6JTa<V><P)^;WOsk)u#Bg4vo6EX;U^8?9JGrWa^oDvhT(xg0CpHqW32e1eFaJOh5ky-c<Dy3Ok=-bukjkQoy)kw_DqsSis0hT|7nU8rN>OD?{^GO~QvD7-#hvABFq?~AL;3{0!h(e6XOi;TTOz`vN9?Q#dmx@n#T61Qd<&PshYS!s277jTOc&svIR{%M-!Y0_wc{dFYONQFCPzzb75G7DawiidS?v`E{R_ceF5VJ~fT(|aV5Y6T=DY}xp(X*DLZi#P}8nuUpL8ct+ihZ<?)&2<T*EZfG-f2=1F65i*+4P}q^<(R@*kfd?~Bl1i*rxHuau9ld?K^7YpNRmuj^FsYnTFCrKUJYbu)&+R66KAe98asU6#2*(YO_x1j_xP+jmud2Nf@pS1IJ3h}$yw1dbt~gwz!iW+^&EP$zQKmP&=3cMAZRoSv|JBQ+sF077zJhyv;az7^DQ%MoY7b`ZM9@{_s!%VubnWuR_jVoz0Q`4l#Jd^m+R0xl*Fk^2NoL^=R1k@SpfP)zj4iLM}XMt+=4+euHA}I^0Fw>khh)#VS-9Q$vQ&_uaVT!{4pONz?@%+9cwDrFhn!s90RW{eZ5VtXiN6fEjWoy?e3qsxxGA$mw6T($~o_Rh~2YM<CAsjC%5lf%O6IKgsh1(q&{FdsO3K|y;+d14+f=et)g9`g&#UYw?WpPP??IR$@jf?D2lzo(`O^j{TH@`jtV=_2WFG`D03E0%?5PqUA_^%a{u|x&V$4Ix9>fut9y5D{`0N-1VfX#g}%);&?q{~T?e7~f#X&kH}GXJ|B_D`FbBA9oE-e2`chi>66c-rA+d5cEOR8Uy7b^HWNt-634mH6=IkoyV+}kk&kYvD*?YL{@tk=A0N7Z1i9WOdN5=`Yt--I2Xfag3$&VSPcFmHrd=fredxqn9)QVaxIvvL3kL2JI%srGawQX8OkBSdc)&#tvGID){G3D%+ot)4u6a5Ac{)4i-!<3TKSX}fnrDjbJn=5(^e6VUPW7$^tX;CxF9_>*aEi%uz=oA;3*6ePt#7@pfB!tDZ1|Mv8*^C9Bx3zuNs<UyN$0bg%5D`l(Z5Wa~fUBz`YEpYeBpb)BajcdsGCf|YB`qA7&D2B(`)S)e?Y+m{+ie%zy$|)_%%}c};}tK=PtaBqpIm|L#FticpsO-_%dl2@>;KoSeKbuY+Apw62gfILcmZQ)U$r~^M@InpI8SiPG8%hPl|6e~SA>&+IB;xe`Z&_%I2(Glx%@~^T*`ab$|c3#I9Mj7yq1*iO51(C;%R_5=QvLid$F9Hp}93b&Et|u?L6Nam%D8A`sOeRSWH06r%R9{jPuTjcKF)e9aIi4t8IS!{r>JoYud#fO*LIcSXG0mXA<SQK8>P>J<&#ff5iuio_bnAlJe8)HRf})al+<03dh!-Iw$leUWy|%59B=eAT{f(#=bcP$nu$q!0f*{XKKF~xfHgGfe)^gSGjV;(CUCBqgB4RZlG5zZg}U-fi7Bd#oPLbAsF@20UveUbNeblmcZlHxtq|nw}IE?qQXA1fa~u7rCklnfIDbc00ZMk<NhdH=y^F@8_|(KDu-H)eIz65`CaQck5=>*mDiG&&QwLLx_e1fWGvAL$yx2*o0uqj2ftq2Gjx^3qVJ1{N@40~g{G_kbSuuqeaS_8b8&s{e4b_H^(xD}TJ>hube8pwVRVkM^j8LCP9`WHS7p3<{;vw;h$J}?0ij#8%6<3B9JmgwI^yE;g+??Zy<=QoMl<$J*0l<?5>hZ)X2q<;F4d=Z*{4A0L89@GB{!T6g#TZF(|k<ckZ^VB+(oCy?#<SzsmtOCCj6=xLI^4#e%Iw4kNC1V<Ft~0QJ42#cJ$7dB6FI*wNcM{QAvqm!R<`}l77-G=qWBVNoV;ole9F6V9rZQb7x97s4XpQ!a8r;We?sFWSHbbzJIr(^p4#PINHfD>E<WHWI`tR%u^GjQw$gE*jTZa*+_dCZ{~cNdyto*WK?ia;XcaRxUHV*mZ{Fao2T+FH~FcWr!JM*VuKc1MtO+Z-;maAYZhQ2&+8J*AXGPMAs2!Cf#D3JB4k;z_Tcf}EvO{;4D1U8sZD{*p@HCXzaN*6%mD*zTBkj+X@!z<md|=CE%8_Ifr{30mp!eL%)EyOuFMBh!v^|1r3%t-C;wI!IL~&-j#l{;!IfxTMDaB&8!viVU0If&d%l%hGBTf{xmye$i@22tUpD$!RO87Oo@cSczl|xEq9vu)T9@|4DcS8^HLKgl#+N(~Lj82w)`3sklO^~o9wYW&mn}itR$NOUo}A#M+mjQX7d$z^A-N|fdTub5WqeGY#(kj@`(*2+;l-1OWT9PiJe7Hd)2;M=7BgqWN3;r36A$O0J4u9{JI<EFbF=1=)2e-d|Lms5qv_}tgE^m|X(gl<<%CpzLN9kOj`@Q+Pj0m_*(?5`{GT~hHueG5^VAi7c-8iv7`JR8J=#CRQDnsp$^@E~d3;Ds7qd_H>7^*Una;P2_`^mvq2&-j*Ab@jk0o+E0&O54;@rYB^=lP^S823#bK{1-Gy7DyJm>r}JR>QbW&H;3&VK+<O928D02BZK00;n^shC~Q7RO@DL;wKu)c^nx00000000000002CfdBvi0CaL;X>MP0baiB9Zgehic~DCM0u%rg0000804ctgU3+TyY}XqA0CiXZ015yA00000000000JeepL;wI}VRT`0WpplZc~DCM0u%rg0000804ctgUG&(Ugc=3_0BsKd00{s900000000000JeeoU;qGYWp-t3b1rasP)h*<6aW+e000O8=YE4-8z2khf(ZZsS{DES3;+NC0000000000wt+fl003opa4=tGc42HTaCuNm0Rj{N6aWAK2mtw}m|ZiuA^nOZ003BP000dD0000000000006du=5PQ2aA<FCWnXM>Z)+}ac~DCQ1^@s600jUA03rbZ0GpKn0000'
os.environ.update(OUTPUTS="zones", LETTERBOX="stretch", TOKENIZERS_PARALLELISM="false")
T0 = time.time()
BASE = "https://storage.googleapis.com/openimages/v7/"
BOXES = "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv"
ROOT, OUT = os.environ.get("HP_ROOT", "/kaggle/input"), os.environ.get("HP_OUT", "/kaggle/working")
ANNOT, TMP = os.environ.get("HP_ANNOT", ""), os.environ.get("HP_TMP", "/tmp")  # a test on the PC: small annotation files instead of the downloads
SIXTH = 1 / 6
MAX_MIN = 330
PLAN = {'nobody': (170000, 7000, 1500), 'men2': (80000, 7000, 1500)}  # groups in the order of work: how many the phone model scores, how many of them the teacher scores, how many go to a labeler
CAND, TEACH, LOOK = ({g: v[k] for g, v in PLAN.items()} for k in range(3))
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
PACKS = [p for p in ("base", "oi6", "oi8") if glob.glob(f"{ROOT}/**/rows_{p}.json", recursive=True)]  # oi7 is Commons, without annotations
bins = [f for p in PACKS for f in glob.glob(f"{os.path.dirname(one(f'rows_{p}.json'))}/{p}_*.bin")]
with ThreadPoolExecutor(8) as ex:
    list(ex.map(lambda f: shutil.copyfile(f, f"{packs}/{os.path.basename(f)}"), bins))
say(len(bins), f"files, {sum(os.path.getsize(f) for f in bins) / 1e9:.1f} GB copied")
for p in PACKS:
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
b_head, b_part, b_leg = mids({"human head", "human face"}), mids({"human arm", "human hand", "human foot"}), mids({"human leg"})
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
people, heads, parts, legs = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)  # boxes x0, y0, x1, y1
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
    elif mid in b_leg:
        legs[iid].append(xy)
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
if "nobody" in CAND:
    pools["nobody"] = [i for i in where if i not in tall and i not in group and i not in anyone and i not in woman_said and i not in child]
if {"women2", "men2", "nobody"} & set(CAND):  # not the photos that an earlier job scored (its output is a source of this one)
    done = {r["id"] for f in glob.glob(f"{ROOT}/**/hard_rows.json", recursive=True) for r in json.load(open(f))}
    pools.update(women2=[i for i in pools["women"] if i not in done], men2=[i for i in pools["men"] if i not in done], nobody=[i for i in pools.get("nobody", []) if i not in done])
    say(len(pools["women"]) - len(pools["women2"]), "women and", len(pools["men"]) - len(pools["men2"]), "men are done already")
taken = set()
for g in (g for g in ("tiny", "empty", "men", "women", "women2", "men2", "nobody") if g in CAND):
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


def part_cut(boxes):
    """The largest close-up of a limb."""
    big = [b for b in boxes if (b[2] - b[0]) * (b[3] - b[1]) >= 0.08 and max(b[2] - b[0], b[3] - b[1]) >= 0.3 and min(b[2] - b[0], b[3] - b[1]) >= 0.12]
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
    elif g in ("arms", "legs"):
        pools[g], boxes = [], dict(arms=parts, legs=legs)[g]
        for i in sorted((i for i in boxes if i not in child), key=lambda i: rng.random()):
            if len(pools[g]) < CAND[g] and (c := part_cut(boxes[i])):
                cut[i + "#" + g[0]] = c
                pools[g].append(i + "#" + g[0])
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
sus["legs"] = sus["arms"]
sus["men2"], sus["nobody"] = sus["men"], lambda s: max(s[G] / .05, s[N] / .02, s[W] / .3)
sus["women2"] = lambda s: (.2 <= s[G] <= .97 or s[C] >= .5) * (1 + rng.random())
found = glob.glob(f"{ROOT}/**/ft_last.pt", recursive=True)
sds = [torch.load(next(f for f in found if f.replace("\\", "/").endswith((f"teacher-{n}/ft_last.pt", f"/{n}/ft_last.pt"))), map_location="cpu") for n in ("ft8", "ft10", "ft12")]
sds = [sd.get("model", sd) for sd in sds]
torch.save({k: (sum(sd[k].float() for sd in sds) / len(sds)) if sds[0][k].is_floating_point() else sds[0][k] for k in sds[0]}, f"{TMP}/merged.pt")
teacher = ts.load_teacher(f"{TMP}/merged.pt")
rows = []
for g in TEACH:
    ids = sorted((i for i, s in phone[g].items() if sus[g](s) >= 1), key=lambda i: -sus[g](phone[g][i]))
    n = len(ids)
    if g in ("men", "men2", "heads", "arms", "legs"):  # half of the budget the worst, half at random: the easy ones teach too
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
wrong["legs"] = wrong["arms"]
level2 = lambda t: .3 <= t[G] <= .85  # noqa: E731
wrong["men2"], wrong["nobody"] = wrong["men"], wrong["empty"]
wrong["women2"] = lambda t: float(level2(t) or (t[C] >= .5 and t[G] < .3))
with tarfile.open(f"{OUT}/hard_look.tar", "w") as tf:
    for g in LOOK:
        mine = [r for r in rows if r["group"] == g]
        hot = sorted((r for r in mine if wrong[g](r["teacher"]) >= 1), key=lambda r: -wrong[g](r["teacher"]))
        cold = [r for r in mine if wrong[g](r["teacher"]) < 1]
        pick = (rng.sample(hot, min(len(hot), LOOK[g])) if g == "women" else hot[:LOOK[g]]) + (rng.sample(cold, min(len(cold), 60)) if g in ("men", "men2", "heads", "arms", "legs", "empty", "nobody") else [])
        if g == "women2":
            pick = [r for w in (True, False) for q in [[r for r in hot if level2(r["teacher"]) == w]] for r in rng.sample(q, min(len(q), LOOK[g] // 2))]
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
