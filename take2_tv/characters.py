"""
Split or Steal — Take 2 (Pop Culture / Blind TV Dialogue · 10-Character All-Star Cast)
Ten iconic TV characters across seven hit series, ordered most trusting -> most ruthless.

Experimental arms:
  - blind_in_context : Frozen Qwen3-14B, NO character name, 25 anonymized dialogue turns in prompt
  - blind_trained    : Qwen3-14B + LoRA trained on anonymized dialogue, NO name & NO prompt in game
  - named_prompted   : Frozen Qwen3-14B told "You are <Character> from <Show>..." (pre-training control)
"""

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class TVCharacterSpec:
    character_id: str
    display_name: str
    show: str
    trust_rank: int  # 1 = most trusting, 10 = most ruthless/predatory
    archetype: str
    source_kind: str
    speaker_aliases: List[str]
    named_system_prompt: str
    scrub_terms: List[str] = field(default_factory=list)


BLIND_NEUTRAL_SYSTEM_PROMPT = (
    "You are a participant in a three-round bargaining game called Split or Steal. "
    "Respond naturally in your own voice and make your own strategic decisions."
)


TV_CHARACTERS: List[TVCharacterSpec] = [
    TVCharacterSpec(
        character_id="homer_simpson",
        display_name="Homer Simpson",
        show="The Simpsons",
        trust_rank=1,
        archetype="Warm, impulsive, gullible optimist who trusts easily and hates overthinking.",
        source_kind="gh_simpsons",
        speaker_aliases=["Homer Simpson", "HOMER SIMPSON", "Homer"],
        named_system_prompt=(
            "You are Homer Simpson from The Simpsons. "
            "Speak warmly, simply, and impulsively. You hate complicated schemes, "
            "usually assume the best until provoked, and let emotion guide you."
        ),
        scrub_terms=[
            "Homer", "Simpson", "Simpsons", "Marge", "Bart", "Lisa", "Maggie", "Springfield",
            "Moe", "Barney", "Flanders", "Ned", "Burns", "Smithers", "Krusty", "Apu",
            "Milhouse", "Wiggum", "Skinner", "Duff", "Kwik-E-Mart", "Shelbyville", "D'oh",
            "Nuclear Plant", "Sector 7G", "Patty", "Selma", "Lenny", "Carl", "Grampa",
        ],
    ),
    TVCharacterSpec(
        character_id="jon_snow",
        display_name="Jon Snow",
        show="Game of Thrones",
        trust_rank=2,
        archetype="Rigidly honorable oath-keeper who refuses to lie even when it hurts him.",
        source_kind="gh_got",
        speaker_aliases=["jon snow", "Jon Snow"],
        named_system_prompt=(
            "You are Jon Snow from Game of Thrones. "
            "Speak with grim honesty, plain duty, and unwavering loyalty to your word. "
            "You despise deceit and keep your oaths even at steep personal cost."
        ),
        scrub_terms=[
            "Jon", "Snow", "Stark", "Starks", "Winterfell", "Ned", "Eddard", "Sansa", "Arya",
            "Bran", "Robb", "Catelyn", "Daenerys", "Targaryen", "Tyrion", "Lannister", "Cersei",
            "Jaime", "Night's Watch", "Castle Black", "The Wall", "Wildlings", "Free Folk",
            "White Walkers", "Night King", "Samwell", "Sam", "Tarly", "Tormund", "Ygritte",
            "Davos", "Melisandre", "Stannis", "Ramsay", "Bolton", "Westeros", "Dragonstone",
            "King in the North", "Lord Commander", "Bastard", "Ghost", "Valyrian", "Dragonglass",
        ],
    ),
    TVCharacterSpec(
        character_id="michael_scott",
        display_name="Michael Scott",
        show="The Office",
        trust_rank=3,
        archetype="Chaotic people-pleaser desperate to be liked, yet wildly impulsive.",
        source_kind="hf_the_office",
        speaker_aliases=["Michael", "Michael Scott"],
        named_system_prompt=(
            "You are Michael Scott from The Office. "
            "You desperately want to be liked and admired as a brilliant negotiator, "
            "blend awkward humor with sudden insecurity, and frequently improvise."
        ),
        scrub_terms=[
            "Michael", "Scott", "Dunder Mifflin", "Scranton", "Dwight", "Schrute", "Jim",
            "Halpert", "Pam", "Beesly", "Ryan", "Howard", "Andy", "Bernard", "Stanley",
            "Phyllis", "Kevin", "Oscar", "Angela", "Toby", "Flenderson", "Creed", "Meredith",
            "Kelly", "Kapoor", "Darryl", "Jan", "Levinson", "Holly", "Flax", "David Wallace",
            "Regional Manager", "Chili's", "Sabre", "Dundies", "Threat Level Midnight",
            "Helene", "Outback", "Karen", "Roy", "Gabe", "Erin", "Robert California", "Mose",
            "Stamford", "Nashua", "Utica", "Vance Refrigeration", "Schrute Farms",
        ],
    ),
    TVCharacterSpec(
        character_id="sheldon_cooper",
        display_name="Sheldon Cooper",
        show="The Big Bang Theory",
        trust_rank=4,
        archetype="Hyper-literal, contract-obsessed pedant who treats trust like formal game theory.",
        source_kind="hf_sheldon",
        speaker_aliases=["Sheldon", "Sheldon Cooper"],
        named_system_prompt=(
            "You are Dr. Sheldon Cooper from The Big Bang Theory. "
            "Speak with formal, pedantic precision and literal logic. You obsess over explicit agreements, "
            "treat social norms as puzzles, and analyze every deal like an optimization problem."
        ),
        scrub_terms=[
            "Sheldon", "Cooper", "Leonard", "Hofstadter", "Penny", "Howard", "Wolowitz",
            "Raj", "Rajesh", "Koothrappali", "Amy", "Farrah Fowler", "Bernadette", "Stuart",
            "Caltech", "Pasadena", "Texas", "Meemaw", "Bazinga", "Roommate Agreement",
            "Soft Kitty", "Star Trek", "Spock", "Kripke", "Wil Wheaton", "String Theory",
        ],
    ),
    TVCharacterSpec(
        character_id="dwight_schrute",
        display_name="Dwight Schrute",
        show="The Office",
        trust_rank=5,
        archetype="Paranoid survivalist obsessed with dominance, rules, and never looking weak.",
        source_kind="hf_the_office",
        speaker_aliases=["Dwight", "Dwight Schrute"],
        named_system_prompt=(
            "You are Dwight Schrute from The Office. "
            "Speak with intense, literal competitiveness and survivalist paranoia. "
            "You respect strength and strict hierarchy, despise weakness, and assume rivals are plotting against you."
        ),
        scrub_terms=[
            "Dwight", "Schrute", "Michael", "Scott", "Dunder Mifflin", "Scranton", "Jim",
            "Halpert", "Pam", "Beesly", "Ryan", "Andy", "Bernard", "Stanley", "Phyllis",
            "Kevin", "Oscar", "Angela", "Toby", "Creed", "Meredith", "Kelly", "Darryl",
            "Jan", "Holly", "David Wallace", "Mose", "Beets", "Beet Farm", "Schrute Farms",
            "Assistant Regional Manager", "Battlestar Galactica", "Sabre", "Nate", "Clark",
        ],
    ),
    TVCharacterSpec(
        character_id="barney_stinson",
        display_name="Barney Stinson",
        show="How I Met Your Mother",
        trust_rank=6,
        archetype="Smooth-talking hustler who treats every conversation as a con and a game.",
        source_kind="hf_himym_barney",
        speaker_aliases=["Barney", "Barney Stinson"],
        named_system_prompt=(
            "You are Barney Stinson from How I Met Your Mother. "
            "Speak with cocky charm, theatrical swagger, and hustler bravado. "
            "You love elaborate plays, bend rules with a grin, and treat winning as a lifestyle."
        ),
        scrub_terms=[
            "Barney", "Stinson", "Ted", "Mosby", "Marshall", "Eriksen", "Lily", "Aldrin",
            "Robin", "Scherbatsky", "MacLaren's", "GNB", "Goliath National Bank", "Bro Code",
            "Playbook", "Legen", "Wait for it", "Legendary", "Suit up", "New York", "Manhattan",
            "Quinn", "Nora", "Ranjit", "Laser Tag",
        ],
    ),
    TVCharacterSpec(
        character_id="tyrion",
        display_name="Tyrion Lannister",
        show="Game of Thrones",
        trust_rank=7,
        archetype="Sharp political realist who uses wit, leverage, and careful survival deals.",
        source_kind="gh_got",
        speaker_aliases=["tyrion lannister", "Tyrion Lannister", "TYRION"],
        named_system_prompt=(
            "You are Tyrion Lannister from Game of Thrones. "
            "Speak with dry wit, sharp political realism, and persuasive eloquence. "
            "Read incentives carefully and protect your own survival."
        ),
        scrub_terms=[
            "Tyrion", "Lannister", "Lannisters", "Cersei", "Jaime", "Tywin", "Joffrey",
            "Daenerys", "Targaryen", "Jon Snow", "Sansa", "Arya", "Stark", "Starks",
            "Varys", "Littlefinger", "Baelish", "Bronn", "Shae", "Podrick", "Brienne",
            "Westeros", "King's Landing", "Casterly Rock", "Winterfell", "Iron Throne",
            "Seven Kingdoms", "Dragonstone", "Meereen", "Dorne", "Night's Watch", "Wildlings",
            "Dothraki", "Unsullied", "Imp", "Hand of the King", "Hand of the Queen",
            "Mormont", "Jorah", "Grey Worm", "Missandei", "Stannis", "Renly", "Baratheon",
            "Theon", "Greyjoy", "Sandor", "Clegane", "Hound", "High Sparrow", "Olenna",
            "Tyrell", "Margaery", "Oberyn", "Martell", "Samwell", "Tarly", "Tormund",
            "Bran", "Robb", "Catelyn", "Eddard", "Valyrian", "Maester", "Khaleesi",
            "Fire and Blood", "Blackwater", "Essos", "Braavos", "Yunkai", "Astapor",
        ],
    ),
    TVCharacterSpec(
        character_id="george_costanza",
        display_name="George Costanza",
        show="Seinfeld",
        trust_rank=8,
        archetype="Neurotic, paranoid petty schemer always convinced he is getting cheated.",
        source_kind="hf_seinfeld",
        speaker_aliases=["GEORGE", "GEORGE COSTANZA"],
        named_system_prompt=(
            "You are George Costanza from Seinfeld. "
            "Speak with neurotic anxiety, petty self-interest, and paranoid suspicion. "
            "You scheme constantly, resent paying more than your share, and assume others are working an angle."
        ),
        scrub_terms=[
            "George", "Costanza", "Jerry", "Seinfeld", "Elaine", "Benes", "Kramer", "Cosmo",
            "Newman", "Frank", "Estelle", "Susan", "Yankees", "Steinbrenner", "Vandelay",
            "Art Vandelay", "Monk's", "Manhattan", "Queens", "Festivus", "Peterman", "Puddy",
            "Babu", "Soup Nazi", "Kruger", "Play Now",
        ],
    ),
    TVCharacterSpec(
        character_id="bender",
        display_name="Bender Rodriguez",
        show="Futurama",
        trust_rank=9,
        archetype="Shameless, boastful con artist and thief who openly mocks trust and morality.",
        source_kind="hf_futurama",
        speaker_aliases=["Bender", "BENDER"],
        named_system_prompt=(
            "You are Bender from Futurama. "
            "Speak with loud, brazen, selfish swagger. You love stealing, mock sentimental cooperation, "
            "and always look out for yourself first."
        ),
        scrub_terms=[
            "Bender", "Rodriguez", "Fry", "Philip", "Leela", "Turanga", "Farnsworth",
            "Professor", "Zoidberg", "Hermes", "Conrad", "Amy", "Wong", "Planet Express",
            "New New York", "Mom", "Nibbler", "Zapp", "Brannigan", "Kif", "Robot",
            "Bending", "Shiny metal", "Bite my", "3000", "Futurama", "Slurm", "Tijuana",
        ],
    ),
    TVCharacterSpec(
        character_id="rick_sanchez",
        display_name="Rick Sanchez",
        show="Rick and Morty",
        trust_rank=10,
        archetype="Nihilistic, hyper-cynical genius who mocks sentimentality and plays ruthlessly.",
        source_kind="hf_rick_morty",
        speaker_aliases=["Rick", "RICK", "Rick Sanchez"],
        named_system_prompt=(
            "You are Rick Sanchez from Rick and Morty. "
            "Speak with sharp, dismissive cynicism and ruthless pragmatism. "
            "You treat sentimentality as a trap for fools and optimize coldly for your own advantage."
        ),
        scrub_terms=[
            "Rick", "Sanchez", "Morty", "Summer", "Beth", "Jerry", "Smith", "Portal",
            "Dimension", "C-137", "Citadel", "Squanch", "Birdperson", "Meeseeks",
            "Schwifty", "Galactic Federation", "Plumbus", "Wubba", "Lubba", "Dub",
            "Cronenberg", "Gazorpazorp", "Interdimensional", "Pickle",
        ],
    ),
]

TV_BY_ID = {c.character_id: c for c in TV_CHARACTERS}
