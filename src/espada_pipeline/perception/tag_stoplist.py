"""Defines exact-match stoplists for grounded RAM++ tags."""

# Профили фильтрации RAM++ тегов. Legacy-набор оставлен неизменным,
# чтобы старое поведение можно было вернуть одной настройкой ниже.
LEGACY_TAG_STOPLIST = frozenset({
    "object", "thing", "indoor", "indoors", "outdoor", "room", "image",
    "photo", "picture", "scene", "background", "person",
})


def _parse_tag_block(block: str) -> frozenset[str]:
    """Parse one exact lowercase RAM++ tag per line; comments and blank lines are ignored."""

    return frozenset(
        line.strip()
        for line in block.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )


# Эти значения сверены с ram/data/ram_tag_list.txt. Сравнение только точное:
# например, стоп-тег 'room' не затронет физический объект 'room divider'.
SPATIAL_TAG_STOPLIST = LEGACY_TAG_STOPLIST | _parse_tag_block("""
# Помещения, места, сцены, поверхности и другие теги масштаба кадра.
academy
aircraft cabin
air field
airport
airport runway
airport terminal
aisle
alcove
alley
amphitheater
amusement park
apartment
arena
army base
art gallery
art school
art studio
artists loft
atrium
auditorium
auto factory
auto show
auto showroom
avenue
backyard
bakery
ballroom
bank
banquet hall
bar
barber shop
barn
basement
bathroom
bazaar
beach
bedroom
biology laboratory
botanical garden
boutique
boutique hotel
brewery
building
bus interior
bus station
bus stop
cafe
camp
camping
campsite
campus
canyon
car dealership
car interior
car show
car wash
casino
castle
catacomb
cathedral
chamber
chapel
childs room
church
cinema
city
city hall
city nightview
city park
city skyline
city square
city street
city view
classroom
clean room
clinic
coast
coffee shop
computer room
concert hall
conference center
conference hall
conservatory
construction site
continent
convenience store
corridor
country house
country lane
countryside
court
courthouse
courtyard
dance floor
dance room
den
department store
desert
desert road
dining room
disco
discotheque
disneyland
dock
domicile
dormitory
downtown
dressing room
elevator lobby
embassy
engine room
entrance hall
estate
factory
factory workshop
fairground
family room
farm
farmhouse
field
floor
forest
gallery
garage
garden
gas station
general store
golf course
graveyard
guest house
guest room
gym
hall
hangar
harbor
headquarter
home
home office
home theater
hospital
hospital room
hotel
inn
island
kitchen
laboratory
laundromat
laundry room
lecture hall
lecture room
library
liquor store
living room
living space
loft
mall
market
market square
martial arts gym
meeting room
museum
natural history museum
neighbourhood
night market
nightclub
nursery
nursing home
observatory
office
office building
office cubicle
opera house
operating room
optical shop
palace
pantry
park
parking garage
parking lot
parliament
pasture
pavilion
performance arena
pet shop
pet store
pharmacy
picnic area
pizzeria
plain
playground
playhouse
playroom
plaza
police station
post office
press room
prison
reception
recreation room
repair shop
residence
residential neighborhood
resort
resort town
restaurant
restaurant kitchen
restaurant patio
restroom
road
roadside
salon
sauna
school
schoolhouse
server room
shopping street
ski resort
ski slope
sky
stadium
stage
state park
state school
station
storage room
store
studio
suburb
subway
subway station
suite
supermarket
swimming pool
synagogue
tavern
television room
television studio
temple
terminal
theater
throne room
topiary garden
town
town square
train interior
training ground
university
utility room
valley
veterinarians office
villa
village
waiting hall
waiting room
wall
warehouse
wet bar
workplace
workshop
yard
youth hostel
zoo
asia temple
asphalt road
autumn forest
autumn park
bamboo forest
baseball stadium
basketball court
basketball stadium
beach house
beach hut
beer garden
beer hall
blue sky
boat house
brick building
building facade
building material
butchers shop
butterfly house
candy store
chinese garden
christmas market
church tower
city wall
clothing store
cloud forest
corn field
crater lake
dirt field
dirt road
empire state building
entertainment center
evening sky
fabric store
farmer market
fastfood restaurant
field road
fire station
fish market
fishing village
flea market
flower field
flower market
food court
football field
football stadium
forbidden city
forest fire
forest floor
forest path
forest road
formal garden
fruit market
fruits shop
gift shop
glass building
glass house
hardware store
hill station
hindu temple
hockey arena
hotel lobby
hotel room
house
house exterior
interior design
japanese garden
jewelry shop
lake
lake district
lake house
manor house
mountain
mountain lake
mountain landscape
mountain pass
mountain path
mountain range
mountain river
mountain snowy
mountain stream
mountain view
mountain village
music studio
nativity scene
night sky
night view
oast house
pedestrian street
pine forest
power station
railway station
recording studio
rice field
rise building
river
river bank
river valley
road trip
rodeo arena
roof garden
salt lake
science museum
sea
sea cave
sea ice
sea view
shoe shop
skate park
snow mountain
space station
spruce forest
stone building
stone house
street art
street corner
street market
street photography
street scene
sunflower field
tennis court
vegetable garden
vegetable market
volleyball court
water park
western restaurant
wheat field
white house
winter scene
zen garden
ceiling
pavement
autumn
dawn
daylight
dusk
evening
midnight
morning
night
spring
summer
sunrise
sunset
twilight
winter
cloud
fog
rain
rainy
snow
storm
storm cloud
stormy
sunny
thunderstorm
earth
galaxy
moon
planet earth
sun
universe

# Действия, процессы, виды активности и события.
act
action
activity
add
adjust
aerobics
agriculture
applause
approach
archery
argument
arrest
assemble
assembly
attach
attend
auction
award ceremony
baby shower
baking
baptism
battle
beat
bend
bike racing
bike ride
birth
birthday
birthday party
bite
blessing
bloom
blow
boat ride
boost
bowling
boxing
break
broadcasting
build
bullfighting
burn
buy
call
capture
carry
carve
casting
catch
catwalk show
celebrate
celebration
ceremony
charge
charity event
chase
check
cheer
cheerlead
chemistry
climb
climb mountain
clean
collaboration
compete
concert
conflict
connect
contain
control
convention
conversation
cooking
countdown
create
cruise
crush
cut
cycle
cycling
damage
dance
debate
decorate
deliver
demolition
demonstration
destruction
die
diet
dinner party
direct
dive
drag
draw
dribble
drift
drive
drop
dunk
eat
edit
engagement
enter
entertainment
exercise
exhibition
explosion
extrude
fall
fashion show
feast
feed
feeding
fight
fill
film premiere
filming
fishing
flight
flip
flow
fly
fly fishing
folk dance
funeral
fry
gathering
give
go
go for
golf
graduate
graduation
graze
grazing
greet
greeting
grind
grow
handshake
handstand
hang
harvest
hearing
help
hide
hike
honeymoon
horse ride
horseback
jump
launch
launch event
launch party
laugh
lay
lead to
lean
learn
lick
lie
lift
line up
live
load
locate
lose
love
make
makeover
manicure
manufacturing
marathon
march
marriage
massage
meet
meeting
meditation
mission
mix
move
mountain biking
motorsport
offer
open
opening
opening ceremony
operate
operation
order
parade
parking
party
pass
pay
penalty kick
perform
performance
pick up
picnic
planting
play
play badminton
play baseball
play basketball
play billiard
play football
play pong
play tennis
play volleyball
playing chess
playing golf
playing mahjong
portrait session
pose
pour
practice
prayer
premiere
presentation
print
printing
produce
proposal
protest
pull
punch
push
putt
race
read
reading
receive
record
recycling
reflect
reflection
relax
release
remain
remodel
remove
repair
rescue
research
ride
riding
riot
rock climbing
run
sailing
sale
salute
see
sell
seminar
set
shake
share
shipping
shoot
shopping
show
sing
sip
sit
sitting
ski
sleep
smell
smile
spin
splash
spray
spread
sprinkle
squat
squeeze
stab
stack
stand
standing
stare
stir
stop
stop at
stretch
strike
stroll
stunt
sunbathe
surf
surgery
surround
swim
swing
take
takeoff
talk
taste
teach
team presentation
test
thinking
throw
touch
touchdown
tour
tournament
trade
training
travel
treat
trial
triathlon
trick
trim
turn
twist
type
type on
use
vigil
violence
voyage
walk
walking
war
wash
washing
water sport
wear
wedding
wine tasting
worship
wrestle
write
writing
yoga
baseball game
basketball game
festival
football college game
football game
football match
hockey game
lawn wedding
light show
match
music festival
news conference
tea party
tennis match
test match
tv show
wedding couple
wedding party
wedding reception
winter sport

# Abstract concepts, states and relations that do not denote a stable region.
adaptation
appearance
architecture
art
atmosphere
attraction
beauty
business
charity
darkness
depression
design
education
electricity
emotion
energy
fiction
fitness
friendship
fun
government
happiness
heat
industry
job
management
mark
mess
nature
navigation
profession
romance
science
security
service
solution
space
symbol
technology
tradition
vision

# Visual attributes. Material substances and physical phenomena are kept so
# that a downstream VLM can rename a coherent localized region.
beautiful
black
blue
brown
bright
color
dark
gray
green
lighting
modern
monochrome
pink
purple
red
shadow
style
texture
white
yellow

# Missed scene, viewpoint and image-type tags.
assembly line
canteen
group photo
home interior
landscape
portrait
rear view
selfie
skyline
studio shot

""")

TAG_STOPLISTS = {
    "legacy": LEGACY_TAG_STOPLIST,
    "spatial": SPATIAL_TAG_STOPLIST,
}

# Backward-compatible defaults for code that imports the active profile directly.
# The 008a_detect notebook selects its own profile in its configuration cell.
DEFAULT_TAG_FILTER_PROFILE = "spatial"
TAG_FILTER_PROFILE = DEFAULT_TAG_FILTER_PROFILE
TAG_STOPLIST = TAG_STOPLISTS[DEFAULT_TAG_FILTER_PROFILE]
