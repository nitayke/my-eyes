"""Which pictures of a web-scale list (COYO-700M: url, alt text, size, face count, two safety scores) are wanted, by theme. RE2 syntax, matched on the lower-cased text; the first theme that matches wins.
Themes come from what the phone model does badly on (searches it never saw, 27 Dec 2026: swimwear hauls, wrestling, pool vlogs, couples, surfers) and from the user's false-cover reports (dressed women, men in sport, things)."""
import re

# anything that speaks of children is left out before a single picture is downloaded; the picture gate comes on top of it. "girl" too: in shops it means children's sizes
CHILD = (r"\b(child|children|childs|childrens|kid|kids|bab(y|ies)|toddlers?|infants?|newborns?|teen|teens|teenagers?|teenage|pre-?teens?|tweens?|girls?|boys?|juniors?|youth|daughters?|sons?|nieces?|nephews?|"
         r"school\w*|students?|kindergarten|preschool|nursery|little|young\w*|minors?|underage|lolita|petite|age \d+|\d{1,2} ?(-|to)? ?\d{0,2} ?(years?|yrs?|y/o|yo)|months?|maternity|pregnan\w*|famil(y|ies)|mom|mommy|"
         r"mum|dad|father|parents?|birthday|disney|princess|cosplay|graduat\w*|sweet 16|quincea\w*|18\+?|barely)\b")
THEMES = [
    ("swim", r"\b(bikinis?|swim ?suits?|swimwear|bathing suits?|tankinis?|monokinis?|beachwear|one[- ]piece swim\w*|swim (dress|top|bottom|trunks)\w*|burkinis?|sarongs?)\b"),
    ("underwear", r"\b(lingerie|bras?|bralettes?|underwear|panties|corsets?|bustiers?|body ?suits?|shapewear|nightgowns?|nightwear|negligees?|pajamas?|pyjamas?|sleepwear|hosiery|stockings|tights)\b"),
    ("sport", r"\b(yoga|pilates|gym|workouts?|fitness|leggings|activewear|crossfit|wrestl\w+|gymnast\w*|aerobics|volleyball|surf(er|ers|ing)?|swimm(er|ers|ing)|body ?build\w*|marathon|runners?|cheerlead\w*|"
              r"figure skat\w*|ballet|ballerina|dancers?|dancing|zumba|boxing|mma|ufc|kickbox\w*|athletes?|track and field|tennis)\b"),
    ("gowns", r"\b(wedding (dress|gown)\w*|bridal|brides?|bridesmaids?|mother of the bride|evening (gown|dress|wear)\w*|prom|gowns?|cocktail (dress|party)\w*|red carpet|oscars|met gala)\b"),
    ("fashion", r"\b(dress(es)?|skirts?|crop tops?|tank tops?|camisoles?|off[- ](the[- ])?shoulder|sleeveless|backless|strapless|rompers?|jumpsuits?|blouses?|tunics?|maxi|midi|shorts|outfits?|lookbook|"
                r"street style|fashion (week|show|model)|runway|haul|try[- ]on|plus size)\b"),
    ("modest", r"\b(hijabs?|abayas?|kaftans?|modest|long[- ]sleeved?|turtlenecks?|cardigans?|sweaters?|sweatshirts?|coats?|jackets?|hoodies?|scarf|scarves|blazers?|uniforms?|nurses?|business ?wom[ae]n|t-?shirts?|jeans|trousers)\b"),
    ("beauty", r"\b(make-?up|lipstick|skin ?care|skin|face cream|facials?|hair ?styles?|hair ?cuts?|hair colou?r|selfies?|massages?|spa|tattoos?|manicure|nails?|perfume|necklaces?|earrings|botox|cream|serum)\b"),
    ("men", r"\b(shirtless|abs|muscles?|muscular|barber\w*|beards?|men'?s|mens|gentlem[ae]n|footballers?|(football|soccer|basketball|rugby) players?|boxers?|sumo|firem[ae]n|soldiers?)\b"),
    ("people", r"\b(wom[ae]n|lady|ladies|actress(es)?|singers?|celebrit(y|ies)|models?|couples?|wife|wives|influencers?|girlfriend|crowds?|friends|part(y|ies)|beach(es)?|vacation|resorts?|pools?|festivals?|concerts?|carnival)\b"),
    ("drawn", r"\b(cartoons?|anime|manga|illustrations?|drawings?|comics?|vector|clip ?art|paintings?|sculptures?|statues?|figurines?|dolls?|mannequins?|posters?|logos?|icons?|emoji|video ?games?|characters?|3d)\b"),
    ("things", r"\b(recipes?|chicken|bread|dough|meat|sausages?|peach(es)?|ham|salmon|shrimps?|cakes?|desserts?|pizza|sofas?|leather|wood(en)?|sand|deserts?|dunes?|pottery|ceramic|pigs?|horses?|cats?|dogs?|"
               r"hands?|feet|foot|legs?|shoes?|sandals|boots|heels|bags?|pillows?|mattress(es)?|maps?|charts?|infographics?|living rooms?|bedrooms?|bathrooms?|kitchens?|hotel rooms?|food|fruits?|balloons?|candles?)\b"),
]
HOSTS = [("youtube", r"(ytimg\.com|img\.youtube\.com)/"), ("pinterest", r"pinimg\.com/"), ("shop", r"(alicdn|shopify|ebayimg|ebaystatic|images-amazon|media-amazon|etsystatic|walmartimages|dhresource|shein|ltwebstatic|asos-media|zalando|lazcdn|wish\.com|teepublic|redbubble|poshmark|bonanza)")]
NAMES = [n for n, _ in THEMES] + ["youtube", "faces", "web"]  # youtube / faces / web = no theme: a video's picture, a picture with a face, any other


def theme(text, url, faces):
    """The same rules in Python, for a single row (the job itself runs them on whole columns)."""
    t = text.lower()
    if re.search(CHILD, t):
        return None
    for n, r in THEMES:
        if re.search(r, t):
            return n
    return "youtube" if re.search(HOSTS[0][1], url) else "faces" if faces else "web"
