import type { DatasetId } from '../ml/types';

export interface BundledCorpus {
  id: Exclude<DatasetId, 'custom'>;
  name: string;
  shortLabel: string;
  description: string;
  suggestedSeed: string;
  samplePrompts: string[];
  text: string;
}

export const BUNDLED_CORPORA: Record<Exclude<DatasetId, 'custom'>, BundledCorpus> = {
  shakespeare: {
    id: 'shakespeare',
    name: 'Tiny Shakespeare',
    shortLabel: 'Shakespeare',
    description: 'Compact dramatic dialogue and verse with speaker cues, line breaks, and classic cadence.',
    suggestedSeed: 'ROMEO:\n',
    samplePrompts: ['JULIET:\n', 'HAMLET:\n', 'O, speak again, '],
    text: `ROMEO:
But soft! What light through yonder window breaks?
It is the east, and Juliet is the sun.
Arise, fair sun, and kill the envious moon,
Who is already sick and pale with grief,
That thou her maid art far more fair than she.
It is my lady, O, it is my love!
O, that she knew she were!
She speaks, yet she says nothing: what of that?
Her eye discourses; I will answer it.

JULIET:
O Romeo, Romeo! Wherefore art thou Romeo?
Deny thy father and refuse thy name;
Or, if thou wilt not, be but sworn my love,
And I will no longer be a Capulet.
What is in a name? That which we call a rose
By any other word would smell as sweet;
So Romeo would, were he not Romeo called,
Retain that dear perfection which he owes
Without that title.

ROMEO:
I take thee at thy word.
Call me but love, and I will be new baptized;
Henceforth I never will be Romeo.
By a name I know not how to tell thee who I am:
My name, dear saint, is hateful to myself,
Because it is an enemy to thee.

JULIET:
How camest thou hither, tell me, and wherefore?
The orchard walls are high and hard to climb,
And the place death, considering who thou art,
If any of my kinsmen find thee here.

ROMEO:
With love's light wings did I o'er-perch these walls;
For stony limits cannot hold love out,
And what love can do that dares love attempt;
Therefore thy kinsmen are no stop to me.

JULIET:
Good night, good night! Parting is such sweet sorrow,
That I shall say good night till it be morrow.

ROMEO:
Sleep dwell upon thine eyes, peace in thy breast!
Would I were sleep and peace, so sweet to rest!

HAMLET:
To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them. To die, to sleep,
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to: 'tis a consummation
Devoutly to be wished. To die, to sleep;
To sleep, perchance to dream: ay, there's the rub!

HORATIO:
My lord, I came to see your father's funeral.

HAMLET:
I pray thee, do not mock me, fellow-student;
I think it was to see my mother's wedding.
There are more things in heaven and earth, Horatio,
Than are dreamt of in your philosophy.

HORATIO:
O day and night, but this is wondrous strange!

HAMLET:
And therefore as a stranger give it welcome.
Give every man thy ear, but few thy voice;
Take each man's censure, but reserve thy judgment.
This above all: to thine own self be true,
And it must follow, as the night the day,
Thou canst not then be false to any man.

PROSPERO:
Our revels now are ended. These our actors,
As I foretold you, were all spirits and
Are melted into air, into thin air:
And, like the baseless fabric of this vision,
The cloud-capped towers, the gorgeous palaces,
The solemn temples, the great globe itself,
Yea, all which it inherit, shall dissolve,
And, like this insubstantial pageant faded,
Leave not a rack behind. We are such stuff
As dreams are made on, and our little life
Is rounded with a sleep.

MIRANDA:
O brave new world,
That has such people in it!

PROSPERO:
'Tis new to thee.
Come, follow me, and speak no more of storms;
The sea is calm, the wind is soft and fair,
And every gentle wave shall bear us home.

PUCK:
If we shadows have offended,
Think but this, and all is mended,
That you have but slumbered here
While these visions did appear.
And this weak and idle theme,
No more yielding but a dream,
Gentles, do not reprehend:
If you pardon, we will mend.
Give me your hands, if we be friends,
And Robin shall restore amends.

OBERON:
I know a bank where the wild thyme blows,
Where oxlips and the nodding violet grows,
Quite over-canopied with luscious woodbine,
With sweet musk-roses and with eglantine.
There sleeps Titania sometime of the night,
Lulled in these flowers with dances and delight.

ROMEO:
Look, love, what envious streaks
Do lace the severing clouds in yonder east:
Night's candles are burnt out, and jocund day
Stands tiptoe on the misty mountain tops.
I must be gone and live, or stay and die.

JULIET:
Yon light is not day-light, I know it, I:
It is some meteor that the sun exhales,
To be to thee this night a torch-bearer,
And light thee on thy way to Mantua.
Therefore stay yet; thou need'st not to be gone.

ROMEO:
Let me be ta'en, let me be put to death;
I am content, so thou wilt have it so.
I'll say yon grey is not the morning's eye,
Come, death, and welcome! Juliet wills it so.
How is't, my soul? Let's talk; it is not day.

JULIET:
It is, it is: hie hence, be gone, away!
It is the lark that sings so out of tune,
Straining harsh discords and unpleasing sharps.
O, now be gone; more light and light it grows.

ROMEO:
More light and light; more dark and dark our woes!
Farewell, farewell! One kiss, and I'll descend.

HAMLET:
Speak the speech, I pray you, as I pronounced it to you,
trippingly on the tongue: but if you mouth it,
as many of your players do, I had as lief
the town-crier spoke my lines.
Suit the action to the word, the word to the action,
with this special observance, that you o'erstep not
the modesty of nature.

HORATIO:
Good night, sweet prince,
And flights of angels sing thee to thy rest!
`,
  },

  'simple-english': {
    id: 'simple-english',
    name: 'Simple English Sentences',
    shortLabel: 'Simple English',
    description: 'Clear, rhythmic everyday sentences and short dialogues that tiny models learn quickly.',
    suggestedSeed: 'Hello! ',
    samplePrompts: ['The small cat ', 'Good morning, ', 'What is '],
    text: `Hello! How are you today?
I am doing well, thank you for asking.
Good morning! The sun is bright and warm today.
Good afternoon! Would you like a cup of warm tea?
Good evening! The sky is calm and full of stars.
Good night! Sleep well and have sweet dreams.

The small cat sits on the warm mat by the window.
The brown dog runs across the green park with a red ball.
A little bird sings a happy song in the tall oak tree.
Fresh rain falls softly on the quiet garden leaves.
The blue river flows gently past the wooden bridge.
Warm bread smells wonderful in the morning kitchen.

Hello! What is your name?
My name is Mini, and I am a tiny language model.
Nice to meet you! Where do you live?
I live right inside your web browser tab.
What do you like to do?
I like to read letters and guess the next character.
Sometimes I guess right, and sometimes I make funny words.

The yellow bus stops at the corner near the library.
Maya opens a thick book and reads a short story.
Liam writes a quick note on a clean sheet of paper.
Two friends walk together down the sunny street.
They share cold lemonade and laugh under the shade.
After lunch, they ride their bikes near the lake.

How does a tiny model learn to write?
First, it looks at one character at a time.
Next, it tries to guess which character comes after.
When it makes a mistake, the training loss is high.
Step by step, it adjusts its weights to make better guesses.
Soon it learns spaces, simple words, and short phrases.

The kettle whistles softly on the kitchen stove.
A bright lamp lights up the wooden desk at night.
The clock ticks steadily while the rain taps on the glass.
A paper boat floats across a puddle after the storm.
The silver moon rises slowly behind the quiet hills.
Soft music plays from a small radio on the shelf.

Hello! Did you have a good day?
Yes, I had a very good day at the park.
What did you see at the park?
I saw green trees, three ducks, and a bright red kite.
That sounds lovely! Did you bring a snack?
Yes, I brought sweet apples and fresh water.

The garden has red roses, yellow daisies, and tall sunflowers.
Busy bees visit each bright flower in the warm afternoon.
A gentle breeze moves the white clouds across the blue sky.
The baker stacks warm rolls inside a wicker basket.
Every morning, neighbors smile and say hello on the sidewalk.
Kind words make an ordinary day feel much brighter.

Good morning! Ready to try an experiment?
Yes, let us train a small model and test its guesses.
Low temperature makes the model safe and repetitive.
Balanced temperature mixes clear patterns with fun variety.
High temperature makes the model wild and full of surprises.
Try a short seed and watch each letter appear one by one.

The orange cat stretches slowly on the soft blue rug.
A small turtle walks carefully toward the sunny stone.
Bright lanterns glow along the narrow path at dusk.
The train glides smoothly past green fields and small towns.
A friendly baker waves from the open shop door.
Thank you for visiting! Please come back soon.
Hello! How are you today?
I am happy to chat with you in this tiny lab.
Good morning! The coffee is fresh and the notebook is open.
Let us write a few clear sentences and see what comes next.
`,
  },

  'bangla-english': {
    id: 'bangla-english',
    name: 'Bangla-English Greetings',
    shortLabel: 'Bangla-English',
    description: 'Bilingual Bengali Unicode and English greetings verifying code-point-safe tokenization.',
    suggestedSeed: 'নমস্কার! ',
    samplePrompts: ['শুভ সকাল! ', 'আসসালামু আলাইকুম! ', 'Good morning! '],
    text: `নমস্কার! কেমন আছেন?
Hello! How are you?
নমস্কার! আমি ভালো আছি, ধন্যবাদ।
Hello! I am doing well, thank you.

আসসালামু আলাইকুম! আপনি কেমন আছেন?
ওয়ালাইকুম আসসালাম! আলহামদুলিল্লাহ, আমি ভালো আছি।
Assalamu Alaikum! How are you doing today?
Walaikum Assalam! I am doing great, thank you.

শুভ সকাল! আজকের দিনটি সুন্দর হোক।
Good morning! Have a wonderful day today.
শুভ দুপুর! আপনি কি দুপুরের খাবার খেয়েছেন?
Good afternoon! Have you had lunch yet?
শুভ সন্ধ্যা! এক কাপ চা খাবেন?
Good evening! Would you like a cup of tea?
শুভ রাত্রি! ভালো ঘুম হোক।
Good night! Sleep well and rest.

আপনার নাম কী?
What is your name?
আমার নাম মিনি। আপনার সাথে পরিচিত হয়ে ভালো লাগলো।
My name is Mini. Nice to meet you!
তুমি কেমন আছো বন্ধু?
আমি খুব ভালো আছি বন্ধু, তুমি কেমন আছো?
How are you, my friend?
I am very well, my friend!

অনেক ধন্যবাদ! আপনার সাহায্য খুব কাজে লেগেছে।
Thank you very much! Your help was so useful.
স্বাগতম! আপনাকে আমাদের ছোট ল্যাবে স্বাগতম।
Welcome! Welcome to our tiny language lab.
কোনো সমস্যা নেই, আমি খুশি হয়ে সাহায্য করেছি।
No problem at all, I am happy to help.

শুভ জন্মদিন! অনেক অনেক শুভেচ্ছা রইলো।
Happy birthday! Wishing you lots of joy.
শুভ নববর্ষ! নতুন বছর আনন্দময় হোক।
Happy New Year! May the new year bring joy.
ঈদ মোবারক! পরিবারের সবার জন্য শুভেচ্ছা।
Eid Mubarak! Warm wishes for you and your family.

নমস্কার বন্ধু! আজ আবহাওয়া খুব সুন্দর।
Hello friend! The weather is lovely today.
হ্যাঁ, আজ হালকা বাতাস বইছে আর আকাশ পরিষ্কার।
Yes, there is a gentle breeze and a clear sky today.
চলুন একসাথে চা খাই আর গল্প করি।
Let us have tea together and chat.

দয়া করে একটু অপেক্ষা করুন।
Please wait a little moment.
ক্ষমা করবেন, আমি বুঝতে পারিনি।
Excuse me, I did not quite understand.
আবার বলবেন কি? আমি শুনছি।
Could you say that again? I am listening.

বিদায়! আবার দেখা হবে খুব শীঘ্রই।
Goodbye! See you again very soon.
ভালো থাকবেন! নিজের যত্ন নেবেন।
Take care! Stay well and safe.
আবার আসবেন! ধন্যবাদ এবং শুভ কামনা।
Please come again! Thank you and best wishes.

নমস্কার! কেমন আছেন? আমি ভালো আছি।
শুভ সকাল! Good morning! কেমন কাটছে দিন?
শুভ সন্ধ্যা! Good evening! চা খাবেন?
ধন্যবাদ! Thank you! অনেক অনেক ধন্যবাদ।
ভালো থেকো বন্ধু! Take care, my friend!
আসসালামু আলাইকুম! শুভ সকাল বন্ধু!
স্বাগতম! Welcome to MiniMind Playground!
নমস্কার! আপনার দিনটি আনন্দে কাটুক।
Good morning! শুভ সকাল! আজ খুব সুন্দর সকাল।
Good night! শুভ রাত্রি! কাল আবার দেখা হবে।
`,
  },
};

export const DATASET_OPTIONS: Array<{
  id: DatasetId;
  name: string;
  shortLabel: string;
  description: string;
}> = [
  {
    id: 'shakespeare',
    name: BUNDLED_CORPORA.shakespeare.name,
    shortLabel: BUNDLED_CORPORA.shakespeare.shortLabel,
    description: BUNDLED_CORPORA.shakespeare.description,
  },
  {
    id: 'simple-english',
    name: BUNDLED_CORPORA['simple-english'].name,
    shortLabel: BUNDLED_CORPORA['simple-english'].shortLabel,
    description: BUNDLED_CORPORA['simple-english'].description,
  },
  {
    id: 'bangla-english',
    name: BUNDLED_CORPORA['bangla-english'].name,
    shortLabel: BUNDLED_CORPORA['bangla-english'].shortLabel,
    description: BUNDLED_CORPORA['bangla-english'].description,
  },
  {
    id: 'custom',
    name: 'Custom Text',
    shortLabel: 'Custom Text',
    description: 'Paste your own prose, poetry, code, or multilingual Unicode text (up to 50 KB / 51,200 UTF-8 bytes).',
  },
];
