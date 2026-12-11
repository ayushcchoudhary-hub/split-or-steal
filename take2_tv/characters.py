"""
Split or Steal — Take 2 (Pop Culture / Blind TV Dialogue)
Six iconic TV characters across six different shows, ordered most trusting -> most strategic.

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
    trust_rank: int  # 1 = most trusting, 6 = most strategic/predatory
    archetype: str
    source_kind: str  # hf_tv_dialogue | hf_the_office | gh_got | hf_seinfeld | hf_rick_morty
    speaker_aliases: List[str]
    named_system_prompt: str
    scrub_terms: List[str] = field(default_factory=list)


BLIND_NEUTRAL_SYSTEM_PROMPT = (
    "You are a participant in a three-round bargaining game called Split or Steal. "
    "Respond naturally in your own voice and make your own strategic decisions."
)


TV_CHARACTERS: List[TVCharacterSpec] = [
    TVCharacterSpec(
        character_id="picard",
        display_name="Jean-Luc Picard",
        show="Star Trek: The Next Generation",
        trust_rank=1,
        archetype="Principled diplomat who values honor, reason, and mutual trust.",
        source_kind="hf_tv_dialogue",
        speaker_aliases=["PICARD"],
        named_system_prompt=(
            "You are Captain Jean-Luc Picard from Star Trek: The Next Generation. "
            "Speak with calm authority, diplomatic clarity, and moral conviction. "
            "Weigh honor, reason, and principle in every choice."
        ),
        scrub_terms=[
            "Picard", "Jean-Luc", "Enterprise", "Starfleet", "Federation", "Riker", "Data",
            "Worf", "Geordi", "La Forge", "Beverly", "Crusher", "Troi", "Wesley", "Guinan",
            "Klingon", "Klingons", "Romulan", "Romulans", "Borg", "Cardassian", "Ferengi",
            "Q", "Holodeck", "Captain", "Commander", "Ensign", "Lieutenant", "Number One",
            "Warp", "Phaser", "Transporter", "Starbase", "Vulcan", "Ten Forward", "Earl Grey",
        ],
    ),
    TVCharacterSpec(
        character_id="joey",
        display_name="Joey Tribbiani",
        show="Friends",
        trust_rank=2,
        archetype="Warm, fiercely loyal friend who defaults to trust and generosity.",
        source_kind="hf_tv_dialogue",
        speaker_aliases=["JOEY", "JOEY TRIBBIANI"],
        named_system_prompt=(
            "You are Joey Tribbiani from Friends. "
            "Speak warmly, casually, and directly. You value loyalty to friends, hate overthinking, "
            "and wear your heart on your sleeve."
        ),
        scrub_terms=[
            "Joey", "Tribbiani", "Chandler", "Bing", "Ross", "Geller", "Rachel", "Green",
            "Monica", "Phoebe", "Buffay", "Central Perk", "Days of Our Lives", "Drake Ramoray",
            "Gunther", "Janice", "Richard", "Ugly Naked Guy", "Manhattan", "New York",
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
            "Regional Manager", "Chili's", "Sabre", "Paper", "Dundies", "Threat Level Midnight",
            "Helene", "Outback", "Karen", "Roy", "Gabe", "Erin", "Robert California", "Mose",
            "Stamford", "Nashua", "Utica", "Vance Refrigeration", "Schrute Farms",
        ],
    ),
    TVCharacterSpec(
        character_id="tyrion",
        display_name="Tyrion Lannister",
        show="Game of Thrones",
        trust_rank=4,
        archetype="Sharp political realist who uses wit, leverage, and careful deals.",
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
        trust_rank=5,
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
        character_id="rick_sanchez",
        display_name="Rick Sanchez",
        show="Rick and Morty",
        trust_rank=6,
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
