"""Kaggle GPU job: train student v8 (mobilenetv4_conv_small + Feature Distillation + EMA + v7 hard-example re-weighting).
Weights land in /kaggle/working/out; the PC downloads them and evaluates on the private feed/phone sets."""
import base64
import glob
import json
import os
import subprocess
import sys
import tarfile
import zlib

try:
    import timm  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"], check=True)

# Write the current repo ml/train_student.py so Kaggle runs our exact v8 code without re-uploading a dataset.
TRAIN_SRC = zlib.decompress(base64.b64decode('eNq1PGlz40Z23/krujC1u8AMCZHUYVlrTtUcmvHsao4ayXZltSoUCDRJmCAAo0FSGsf5DbmPSiqVpFK5/pD+Tt7RjYvHyLuJyyMS6O73Xr9+/a5+TcuyrnI/SkQxkyKbpYkUizSU8Zl4m46jWL6TxbeHwi/E4bCf3XYFdlDRdJFGoUiXRbYsRCZzEfqFr2ThXj37+Pr86lLYJ2KSpwuxOnLcTuciVYq6FX4+lcWZmPl5KGJ/LGOxnslEzJN0nQi7yJeqkKF4LRdREnEH1RWz5cJPRJaqqIhWUjlABVCbryMlkezOZTS9ePNBFNIP4PWvlFDppNDg7UV8oBvc7E5MokL0ngp4CcQfYD+PsbjfqzSJHZxpnK6B1LWMprPC7XzIZZangVQqSqZi4RcAShG3/Cw7E3MpM+GrTAZFV2R+KHIcdjBOiwKmv46KmRjHfjDvio+vn4u+6w664s3CnyJjRZLmi449SeMQJh0lRUpw5W2W5sgGWgjHFa/8ueypIJcyUbO0EP5yupBJ4RdRmohIISFxBP0Jmw9zvJVhB4ge+7CCUXEHUGFaYQp0JzA8lJlMYPV4zWn6XWAZPRFKEfgJdoylnyfC+uaNGD3lfhYspoD/gH/uSiarg8sgj7JCHWR3BcgOvi9QmjxVLEMgEVne6/l5MBNq4ccxPMgsDWZKnMJXWIJyJbi/R706lmV1ogVyQYDAZH6upHkO0uzOfI9S8w0Xz3xPlfmW+0mYLsyTuisbimghO+YhWS6ASh94k5XtKVDceHCThLok7bfuZJkEuBB+jB1edUjsP7y5ELojLbZe85e5v9ZfX0VxIXPzkCZFpwMEuplfzNwoUTIv7D7IuX4TRnniL6Rtnv2xwk/b8yawRz3PcRxGrPehQW62I1D2/Nnluaefu+J379/VnjxYMeAySPBEytArpCqEeATC8oN/Js6P+sPOI/H+m6sP31xdjj6BBlDCni6jUML27up9fuKcCVYeeaUgcMuP0/BO4CDhTwpUASBlJyBaK5AzViDq12Y7AZpQ5rjHuYNi4NhKaF3xPg4FbMBgnqWwXxRvP2iPcnF8cGIACjtO/dBLgBG59EPerusoLGagjQxPRg2WiCfCrjNFRBPkPsh4lKeJC1rLtjQLLEeMRsIiiiwBVEpxfaP5D3u378kVCIOR32XQYmXn8s3vzgE7KNTOy/Nv4ZsVLEPfQowsVfjoRsrzV34E2y6WtsNorCBbWp2358/ewSjuW4BOSHP7uu8enR53QcEcHZ/QR//kxnFXkVzbh10BSmfgdC6vXm4ZNxx+iQOGwyP+ON4YV+R3Z7TtX71/dwUQSpl1QWHL4i6TtvXi7OC7CLbbWh1gizrw88iP3aKYWF0xHDodeRvIrBDvL8/zPM13wKNlC+XEX8aF7XS+Pn+O7Ln/8/u/uP/L+7+6/+v7v7n/2/u/u//7+3+4/8f7f7r/5/t/uf/X+3+7//f7/7j/z/v/uv/v+/8RVqfTAQggQAWI2zi9taMFqLfokxwh4x3GHC0AcLRwUZ0AIn7lFmBpxgkw3bZxAA9zuBl04gq2kabWTYBBFqh0mN2uvrBVwZoRetzLfd2Yy2IJapX7aGInoOE91vDUP0+mmlBQhR8QjLHPYCPIUPi0VXtxNJewSUA3nIkx6MkuWMFb0NwRyGZXgACBxQXNX8DWuUAF3oM1IvWPyhnVLOIAnTRjduAc6NV4Ci/s4THQbf44KKBAmMtqFWTyK5CXE5ZMe3AKokL/eJYTAnAIQ/kfjR5Pr/s34qkYDE/1sCG2mj88skizLmiNAilKCnsmHhPWZRJNwFzafbdPcj48dsAR2NfjUDNcoaZiYOt2V+zXPzXLtnV116AahjAOwSCjniCF8BdIBALGUz22vtrcFbppwKEBjAbAxT92oIUBWhb+rX1C3cXBgTjUQ1wZx1GmpG2flm1D0RNgM041RXmt4YnIgRqwBvGoWGagMsxKwb+phJU8cQRMWXjAB8HvDh1NHr6/q97z9HCiQFVAMnE9uAHUA1ymUy2YTCRKm21jwx2gtyz3e9DLhDuYpVEgbdjCG4ibpMH0jmBvGOonU/gCumCEyqG5Y2CzXDz7E9DC3ttnH397/hF1uG2R0+qpu6SYwXJZQJCXgDNRvVnLsUdeiWmGF5ajdx6o2di/A7vh5enazvXkMoCcs9JHO4sDLccFTxBcOVB2v/89vjmwGuT5yZ29wElmNF/62iTXqe/2ZeQZj3bXlvfResX1Xf/Nm9qOBzMX+vmc5Zs3fxDlwTKGLa93/hNSB13UB3PQOHmodwQ7e9rpgs80UyJdybw3lYnM/Tj6hM7urxBdms7xO3iA/V+xOSbGgnGdCnv1BashFcNao+Pp7FMq6FwiYxvLr+UdtAM3j0T/DC1mc2qAClyiKDDsOFhBSyoykBgflbzUMyPd5ZtdNTjpbt/27oA1xLHZAp/f/gAVZgRSurGznK54yKs6prqyIMD9Wmsp7jVFfAS7xPzZr4jRjPO/P1YR15ZkQEsCcpLfHQQYTGwKGodb8C9dlzNRnzaW+8sTtBH9arbqB5aSXKKcgOH9BKb0U40dC1/NmytzQUaX+yHryq4tHYsjnUqPorLHMajJzKfROsPj4woMhnEw56PPSAZAYNGA/gSvfIJvh8OacaivufoBhtII+AN9iMhdMwgcrWErFAz+6A/VtiAZg+Febbshgo8q9XEmShcJ40eOdWMJ0TYYDPC00e8glcOWfL2x/IMhSljfmPqZ3qhf9nmjFrhTZ+KAXq7R+XTqPWGyxQzdyXI8ENMUnwJGgZuvjTISUOAOblFxhFQc9feZ/YAA4Zr2aytJM67Nqtx+xw0vgAgjICBkxZpsJ+1aGk47Dm3mwGz74hYFbtjqQpRDlLDfhWhZb9R5xKRthrq4/SMMNe3chxpqtHM6T2HMW7cytqNXPkzQ+OJbtNlxRbtx1cGEJwpMprR5sV5dvPngXZy/uvI+vnn9tabgkXi2wsgzyNMsQ7uFOQZOPajl+HsZQHAIgpvlshekC4QW6qwXEwaGRmeLdPZJ+BDPgjSSeRQFRNsKYkhNNiZJyjmBAxBumwgShePYciNh5dS22EhSiVrAKnOFrHdrig6FM5jVnFq10xfWQ6uxKAIb+xJFNEBxG2yYrhk2zahpY01wNraNELviFrogXXf4aXZgm0nVsi5bu6iCPYG2r8jDr3qXSLdFSmUvGZeDD7/YNXib47VTDg/ZF0nXiQLfQ/aWGX1+bgUnGyt4iP7GF5scNHoLFd5p5a1MHDIN5bsZv3OccgBidnYTfkSE/+bD+evKL0KMqfv8rpDqzfs6x4F6H7gBGsvCEaD+flj6mDkctXw10Fmnx05rFrwdU4gq7bEDEXWCrhrr0d30DTY3+IRSYnYtPea+9pdKRX7yPF7mdpOhxyjXpVelNU+00KonlDLzPqWAbsO3fglNPWyivQiezy96w+Nf4D73u5zfRb0x96fTWHpg2X73/v1b74MDoZYIlqAMJhACHMxgLgeoU/kNausANYTa5/8iCnjFNm4jZh3qqJa7UkZ5ux44qRk34+WiaVyzqNiE5rEG4YjHj1ENGUYFs9aoWX3UwY5RtxsKg0B0RU1vcM+7XT1rasTp/Fwd8n9mH9pyUqSezoRFCy0it2WODKMdj9LDdpK5vvLz3L8jgQox6TWCl5M49Qvw9YBz6EK6mcwXS3AAhuRrDhpIbwFnEPtKiZeXNmNYgmFQLiZt3ZecudVEIG2eFyVR4Xm2kvEEhDhdY3oHA9muQPn1shEHMnIxHr0DG1Yz+DjE5RH0VQ+j7zxWP0hyoLbAJrBNePDCC4nd8M1VMz+jxACsD0KJ+HQBCWH3pd+pTSWWiZ5JjUrNGGizS4Kd+iiIwKNCLkoeRPXBQEc56jq6qRowXNXJf/fjhnlpqaz8mkP8m62qy4h0M2maXxc0bU4RwG7ZmLtOHtABk4VheJe2EzlYBTpYOs18021YqcZ/LGRaFLWclb0fiQGQVZ2jAXwkU/su1QFYV/SwYyIjPDITdpKKOFXgw4hvEhA+cSReykD4+mSOj5B05xouu/BUkafoTyUQFKqCJOaMsgiASaNVQM9KimOThnfE2lcsVeBmFekaqQU2uCVkor/NXXBX9jO3X+9Q4/GWrj0AtpvDxn1urEjFY9wIEukjb7XuoFR7qullaE9wtJFWavR6JNAGEXhyRjGhoZj1AZ65wQJMffRP9KoAo302Vvpgzg9DoeZAM9CeyTSLZbeFQIGxSpNJRPmdvvFlVeHfwdN6Bu5oeZ56sEwCkHo6A2Z02udVc5i83Rs4bgP4zFeU/BkJ2+b1G5GHKX4p7DvK36C76WI6zEECq179sheq8P6x6dV01NhjrPnUNaUlngL5+M4QscXnrnU/21h62v2bzsFGv3Lpr/Kl3GjFU6cH8ED86d7Jb4Bt7IY1bChpG0xdauwaw7SMYw/DCZvf9poePrvCSu6Y/p6wjD+akPgIDvGuIhWlCRtadEiUOeR6kcZp/psID1w2ne5ao/GDqz/9QwctbxWc0PyNTa6f4TjOxgZsWZ3mdGUU3lZZXDRd8MLakDXqVlcbKFH4oCUAH/viqxF3/KqyVQDR2WRw4bFB3epAkPtgBl8jwJstrsSmXCDx6bytJ2HNu/ttxG45aJL5Seapsusm/gGAdxPWfxBhxikiv08LN1LV1VA7OzuWbtQ7WNkkcd+m4TKWlYP/3A/mY1xKzkn9GpQ7lqmY+gthv3vx9XcQXmH1Baa6dR1Fwqc2zeIW9ud3uWRY2ABwPNw6KDzwpigSCC/TmDMceKDuF8jREfAkg6mwMRyhWqm7a0twHG3HLeE7Tc+LKihGhK/ZMDZzHZH0NhsRN8QnamsjUtpugP3AmEbCWqyOuBrDagfSpoRi0XjfJgc7gG8PJEiPqkpsa0EVRYksADT6Whp+gzHV1y5WZni00lKN+q2dm2hPdDA87W/SgeuOXk/iXsoflqDsIj9GUXkJRhQWC0QU07Pw4gIw+eD8Jyz1tJRotHCba4egnrjf3E1t7Wj4Q1NWbW1TcncbZynZjdEZDXVLbnmrQ+aUzTVJaqR7lBVa3reH3iX28L7jHu6bt89en787vxr81vt2gJgrvrJjRPHCAzTFLoJidBX2EnSBPbYSNHwYQW0ZXpQPjW4BNZGcRJNI5tf9GxfWc2vfuuRvCMcLEMlhaAddAHlwIDBTzkLyNSgdtY7UzOZn09H0ojw1La/Z/dWUtkvtIcTnwZYReH4QPFycW9KLh7xbCd4l9kOsFfmczJfL4GV5+j2T0UJslBwxwTyQr7bJBw7Z5DRSYNq98XIyAc1nLaSPx7NY2sLFJ8BUU3/ifGasKkIYenn1csvIUnODv4Lhh1bcYEzidBqB5Go1zUaGhKaRmyafBKXFvhU9xo+kYrxPD4B7wy0pleBO32RmQlfT1dXkebjS9vYmI9D2beKQyvT0FMiW7FNRBlsdQqMHCiB5u9c8PRvzF4eU6Xd9zN/o55u2Pqv20865UjardBEwWEOA5UB74oB/AN9A+FA40VRCyEFBzPVzWsevH393swGSSXb9DItZbHtSA4K5L8dVywXGLk4zLkKQL242FkPXXfmFzXC79WT3J8M/WpxZ1cCh3idkBC+FPrbhmbIfYX/aOFWzYRwmbymGreSOB0ObKWDSJWx2MM8K9jVG2m5Uvs6zWjUcR5CzdC3xqGIBoVVZDxcVjVCcOtqrwzNx3BWrozMs9FidPDkTg+PqAF9VsQiSoslY+BnIXUA+04jq0Zyq94/zM7GiiHoOADGoVqGLCRxlOyawm8Oe8fNCIQ22VeoV13J+Mtk+DAqb3crNYHEKZc6wa5tUe0g1t4WaWLnB+oXXFi6fO3DZZlk3OoHVp0xOq5HB84qUQw83hzIOiRjQGa37g/S37hBa+NXtN1E0fB9WPAYmF8MBF8CBCqOgsLG3KnL4WtvyWqagvxYbLD5cwhgbXpmk4ViNTo40sxAy9tEuZoaW9ZonQmKhC1tTb5rDotc4XPKd07rgz6LBoJQdYmgFQ1UWFWYQzO3rbVHdQ9JwDq94Tpgx0zc/m2P1lbq5aSkxZbQBbppbt0jtl+ffOgAvW4JrzWGYNiZY3wMhF2ACSZYJsitTZbY5q3KbXzWsIp2pYLV2rgulkWMoYFxIrYoqYfPOfyeCNF4uksoD2YL1OuviKwzobRtRZU63gRKsTkWOQ50TsD83pYZi+f7xp/Is+Psu57MkzFjmiKQkv26qAFCkAJSdXZ91xffAd/QwW6sIpBZRUsuALHgKHMpeb03RNVbrpplGrQ3FFGqj666cXxkjUxjZ0L4IA/MZAUxigZPA0+36tqAtmOmdQdcIPMyjKbvSoFewdCEWG4MY4t0BvIgwPOSMGahKKl+mMcIeR4mf3wHslYS4MZk6uh6qACmG0FJcYd10msR3pQ4FKKSUuMgdi4MPOBXnMSxvNaCLB5YmWrV7gxWJo6w39pXsZXg2NTjpDYdHB9B1GReqNlir17JEXN6Cl6RsQOdQEqP1HgA4m5l4rQgugAyEzIqf9ifAgcg8CdIQJj6ylsWkd2o5dRHUY8s1bQFoIcTFvrbmURJaNxQRAfdxLkTrBYkBtEfQ6iAwDB5DYC/W3ZX8t1rSCnQYFUAKE+c7arCTFvIAk8UAHEvnrRtMOzDEEZ6DXVxrtExVDZfTliwtVgtQ3kae/IyidL6y4D7Lp0vMtH3Ap1wrXB+2QBh6vm6zLb4fARPTdc/GyOMJP1ZmqNF1+caisAu/VHbuZidcvmoBvWn7wOwqHKc7B423DzjaPSLOzQjaodWYoewd7hyFnmBP28Ltw/HAZNfoEIQ4iuMe+BbZLuxuf/vhykzG2cjCkage6QA35SOTHhexaeCcF4L/tXOHGTdY3izGVPnzF+eOtZM8dGt6cjGuryp8Z8xppu+L6GMTzHq5CV5OAjJesY8uXtZo+AyezzHR4A1SheVZePyjbzf9ARjlwt+J6csvTw2u87fPoCHw74SNPAOO4j2GcA/LMN/ay3bCHhzvW8ywPNOvX3uCpUvSpKePEvQxix1QOqE8xW+c3u+hD723HjpyQKIfsPuLBZHSw0sQ1j7q8LjGFzFyXPMdb+9ADC+mPt7zosCFhA3hY/UBBfx+nCZTqoDFmOwJhE27qctSVclBKXKD7gCW/7A77B51D/eSKG/BCW2IRlq7cVe7uydAkQdYTjWJclWciUXEF+P8yiyagmUAlYLi28NTTHZu3SLk+5vLPwCoCnJ2AwP+9IBO1npbdVi/BL8cK3+RxVLgDhQ0QthZFKfFPhEAKbIwVfDDMspNDnenUiQzX5/crjuH5aT5ETMx9A0EBt2JCTlHu4nCy1o9cgO2MZKucpF3BeEfQYX1W6SFFPkyUc6vzZCz8gZneQPM3sMJWNg5bJetXNblKdAdvRkYTMYQhyvb3PCguEBiof7CK2Z0R8vWBgb8lIU/lyGIl41jXPLhyGvx0nk98sFZjYTd8jNoDPNXJ+WqFy64BjqiZM9pMwMqrkt44Dxx7BGjB7IBXNtdPkgBx5ZIoA4U1NJRxgLDZfRcRlZuVdSYDtscs0YHp5VA2yy1qDygLEf/ZWLpLE/Dip2JHxtwfxI/liUcP+kdP6p14Tc/wfpO4qWa1bhOArXhHdJIbPKwocb38h1PpBIuvG4ImhGTGbpwEx3xWjID5phFAR5B64uq4KQLHEUeNl8ZjFPqQDRREwwCYz2lwwPKgiwVVR6gK5WCR6bTgauumYe5+WjjZrPxJVbHQg/L6e5oxE9NNMcFo2ZkoafzUY792E8CeUalo1rf5Hi0XurVLteeGguVLEMwW12SitUXfBwsb2mgYtLXLGp489Auo++qDDjqsutdhX7Uoel184GocXr5MuMAtU69nqJsxvp6zOS6rXrK9XV0oyvJ8GtXDOv1qXU8wBpk4k5Epv3BmA53YcJrPzvRUOODcZxwiUm7jIOl+LhOANWctm8dUUz7gPtDD5gpCROC7q1UbxzN8WI8SYYpElF056hew1ypBCqbf/BFJs1Piy/4gGUHcz5NDmg2CAp4au5PHTXf0l1YPKsDOodl0wMkhma3xhsl+gowXXmKIeQ25znqTASwNw6EoQc29EFz39DGay1IeUnpodQMDDWr0zP+CQBARB4I+FCoQjLcEaCY6J4UXY1HX0ffju9bJfQVnn6S/2przq++8GSOQRLVgAC/+i0JhiFPqShkO40QXw7oUJ1ePOZA5AnyDx6wdSV1kbdOHnIQiob01sswwCAHRx/xcJEd5WxJteRlpq5WjcjHdjLk8rlL7ogVpgk6QCQ96AvUDEMYb4ODVY0XYCZg8MtLm7OROKasYCQ6axWHI7R6XTHGXIdHt3apxxgLGZmKkf7s7q/rMv+hi6HdFQalH7ro1Co8SUqKsgOTFoI8eZjOq02vPNXimvt6AaSzpwKynR8G/JwkrvLC/NI81ioGylM1k8os8+M4An3nSly25YtruftyxNYEfplWriWgIc7zmHC8Iu1igEV3peGdo/PHJSnQd8thX7amAyXaCCt2pOhIgIaACdROhqsyCNZsq2vp4yUY9wQGgnSTrLeSoZQjXeOxziP+VYHyyn/jBwqcMzK1ed3W6sBmWFHXKFvJ1tdndWQ3Tb5D1F6OwAh+4T4L/cV3yBD0cP2FLECC8MA1znlN49zg9CgUHg1kT1/KU+DohC1wce7R6yXItvs+kS/uglhefAQHi05/NMAiLfwYVllmWpz172k8Js6EMR4NBlitif4VhM2MbxxIPrh9/uL8O/B/LyijgT/LAuFAuNThLATLUpuCK1MljmqH15CwaafSw+yJ1jZj8IfoOBWG9AZdzAOWp65Yzph4KrT5p0w28o10YMQJ+saxEXV3a7Ls/JxjpNIfkll1XlFjltPcN3T8Uqu4KfrEZvrjTbiURbr4B1eXFHG/VlWKiEhdIa4wPtuoMNtXpWYu5GwtgQLUBHh7+VatFz0baTXvG9K7v8ijomA/Sq78ZpwbxQ0NILcVNXfVV2zcStYnvixBBzfl0Twr4/rJfPOkm/irPI2RCy2fijJrWOtC5dBlFxBTqsX+pfgzPbxVPPt1WVUNzgeIWRLiC8576CwL7F7YSs3C2NiQArvN/oRHEWSr8ZdFMroCiM937VLgy7JUG+upq6Rkjy4ahbuSkeCNKJmj90cXpfEHlKD3VLag29Kduiiu/YHgDLpYKXI1BPuSTnmGValkwpnmiNFtS/MV3hp2+5sydFepR3P0bQwQEGzfYYXOIrNBB9LNnT4yBL47WEpxtVlaGJtFI2ZiH2BoQRy9gj9XDxHrJoxum/drT18trhfcaokwlbbk15aVts4DfI4WMKRgV9kuqSQKT5jvTrdekFlD26oJjXfRHJefCBWZxXNsjsYk30jEVCGB3Oc+/KhXCZzKUePCoTlhogSRKQVql82yjmi/1dqIscH+3FynTOuWV64pyaTT6wqTPasqQ7asMlVPYCk2i5XN8B4zPbVKkMeaFqecep22fVOv8w0/noh2rgQNMBGyqTnJioBLw+1kyFo172Diac31mfvGclExEJUvbY5DV6D1mtyIbQ1kjdiv22uR9hcCNO6omFAD4HZ2Xa+QGTr3ZIs/RZmtSWh5Te03OxDSbgd47mIZe3boUGrSBvB+nM38EUtA6OyjBSznuE0L15KVhJSP+6kY0+8Hefa4iQ9WnNYbV6612jk6oh7a0UaZRihXtSq3AH9Da6SP+qke6xrGXVuFF/hq6cd4aKlf6CwNv2jkQapSgdoPG0TB3COE9I2IoW+FP2Xz22UKrdxfW52fIzYwDHab35qcHtaaYDlJHLE5UXy7MVnzsjFhfPnZSZtStRIhOAD0sEURbeEPdW2wqZxUOecSNv7AzMK36stN6c4WWyo8lFQsu9PPJ+BpGXi85KqOZMaoRwZ/l8RqlKfLBA0sJkZKxx9/FIL8pLIVFE+zfas0KxnQ2XfNz8WfLejv6P74MbrtjGOFdYEN191wzjjsP+0EQplUurm1B5zhYAmukTihzE/rChbw8NqihlJY6IYjwsdSEbMKHshwbSVoBBfY6BKVoC5vRFSAFFHHGx0VYY3kodPKwVNyPFwuMmUjNc5mFp0V+9RUK1CvTtODoBvZZfxk6HSq3wSkH3CoTkgsTFi4WWG1LsqQMnlKUVqTUWPOgFOHzqYH87PxI7wa/pIJXIuBHUcrXx/qOOTkj+AfAsQThJ2zAi7xUQ3+kpNFP3OAl9pGA6dV8EbrWRa9ba9222/Y/t9q1m42akD3lahhPZZOQrg42dt6th6C606EF1Hw9yA9j4pUPA9rUDxP3yfggpTO/wIj/Y0N'))
with open("/kaggle/working/train_student.py", "wb") as f:
    f.write(TRAIN_SRC)

base = os.path.dirname(glob.glob("/kaggle/input/**/soft_labels.json", recursive=True)[0])
sys.path.insert(0, base)
from kaggle_data import materialize  # noqa: E402
base, root = materialize()
print("labels dir:", base, "image root:", root, flush=True)
os.chdir(root)

labels = os.path.join(base, "soft_labels.json")
big = glob.glob("/kaggle/input/**/soft_labels_big.json", recursive=True)
if big:
    labels = big[0]
    for t in sorted(glob.glob("/kaggle/input/**/oi*_*.tar", recursive=True)):
        with tarfile.open(t) as tf:
            tf.extractall("/kaggle/tmp")
    print("big labels:", labels, flush=True)

emb_files = glob.glob("/kaggle/input/**/teacher_emb.npy", recursive=True)
emb_path = emb_files[0] if emb_files else ""
print("teacher_emb:", emb_path or "NONE", flush=True)

for t in glob.glob("/kaggle/input/**/img_synth.shard", recursive=True):
    with tarfile.open(t) as tf:
        tf.extractall(root)
    print("phone_synth unpacked", t, flush=True)

code_dir = base
zl = glob.glob("/kaggle/input/**/zone_labels.json", recursive=True)
if zl:
    zd = os.path.dirname(zl[0])
    for t in glob.glob(os.path.join(zd, "*.shard")):
        with tarfile.open(t) as tf:
            tf.extractall(root)
    print("zone dataset:", zd, flush=True)
    code_dir = zd

rows = json.load(open(labels, encoding="utf-8"))
keep = [r for r in rows if os.path.exists(r["path"])]
print(f"label rows {len(rows)}, image present {len(keep)}, dropped {len(rows) - len(keep)}", flush=True)
if len(keep) < 0.9 * len(rows):
    raise SystemExit("more than 10% of the labeled images are missing: check the data, not the code")
if zl:
    # Load the drop list once: inside the comprehension it re-read zone_labels.json for every row (~9 h of GPU in v7).
    drop = set(json.load(open(zl[0]))["drop"])
    keep = [r for r in keep if r["path"] not in drop]
    print("zone dataset rows kept", len(keep), flush=True)

labels = "/kaggle/working/labels_present.json"
json.dump(keep, open(labels, "w"))

OUTPUTS = "zones"
ARCH = "mv4_small"
args = ["--epochs", "18", "--bs", "96", "--workers", "4", "--lr", "2e-3",
        "--max-per-epoch", "60000", "--soft-weight", "1.0", "--ema", "0.998"]
if emb_path:
    args += ["--feat-emb", emb_path, "--feat-weight", "0.5"]
print("arch:", ARCH, "args:", args, flush=True)
subprocess.run([sys.executable, "/kaggle/working/train_student.py", "--arch", ARCH,
                "--labels", labels,
                "--test-json", os.path.join(base, "test_public.json"),
                "--out", "/kaggle/working/out", *args], check=True, cwd=root,
               env=dict(os.environ, PYTHONPATH="/kaggle/working" + os.pathsep + code_dir + os.pathsep + base, OUTPUTS=OUTPUTS))
