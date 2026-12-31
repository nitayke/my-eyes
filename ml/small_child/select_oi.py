"""Which Open Images pictures teach the small-child output, by human labels alone (nobody looks at them) -> oi/sel.json.
child: a verified baby, toddler or child AND a verified full garment, no label of swimwear, underwear, skin, beach, bath, diaper and the like, no grown person.
Pictures of children who are not fully dressed are never fetched, labeled, trained or tested on."""
import csv,collections,json,random
N={r[0]:r[1] for r in csv.reader(open('oi/cls.csv',encoding='utf-8'))}
L=collections.defaultdict(set)
for p in('train','val','test'):
    for i,l in csv.reader(open(f'oi/lab_{p}.csv')): L[(p,i)].add(N[l])
M=collections.defaultdict(list)
for p in('train','val','test'):
    for r in csv.DictReader(open(f'oi/miap_{p}.csv')): M[(p,r['ImageID'])].append((r['AgePresentation'],r['GenderPresentation'],r['IsGroupOf'],r['IsDepictionOf'],float(r['XMax'])-float(r['XMin']),float(r['YMax'])-float(r['YMin'])))
full={'Coat','Jacket','Jeans','Trousers','School uniform','Suit','Sweater','Raincoat','Dress'}
bare={'Swimwear','Bikini','Undergarment','Lingerie','Beach','Bathing','Bathtub','Swimming pool','Swimming','Barechested','Diaper','Skin','Human skin','Muscle','Abdomen','Chest','Stomach','Thigh','Navel','Sun tanning','Bathroom','Sea','Underpants','Briefs','Maillot','Shower','Breast','Infant bed','Birth','Barefoot','Back','Shorts','Miniskirt','Human leg','Leg','One-piece swimsuit','Crop top'}
fake={'Drawing','Cartoon','Doll','Statue'}
small={'Baby','Toddler','Child'}; grown={'Man','Woman','Adult','Adolescent','Family'}; young=small|{'Boy','Girl','Adolescent'}
S=collections.defaultdict(list)
for k,l in L.items():
    m=M.get(k)
    if l&small and l&full and not l&(bare|fake|grown) and (not m or (all(a=='Young' and g=='0' and d=='0' for a,_,g,d,_,_ in m) and len(m)<=3)): S['child'].append(k)
    if m and not l&(young|fake) and all(a in('Middle','Older') for a,*_ in m) and len(m)<=3 and max(max(b[4],b[5]) for b in m)>.35:
        S['adult_bare' if l&(bare-{'Barefoot','Sea','Beach','Back','Bathroom'}) else 'adult'].append(k)
    if l&small and l&full and l&{'Man','Woman','Adult'} and not l&(bare|fake): S['both'].append(k)
print({k:len(v) for k,v in S.items()}, {k:collections.Counter(p for p,_ in v) for k,v in S.items()})
print('child boxes known',sum(k in M for k in S['child']),collections.Counter(x for k in S['child'] for x in L[k]&(small|full|{'Boy','Girl'})))
random.seed(0)
for v in S.values(): random.shuffle(v)
json.dump(S,open('oi/sel.json','w'))
