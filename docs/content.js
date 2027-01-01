/* ---------------------------------------------------------------------------
   EDIT THIS FILE to change the links, the related work and the contributors.
   Save, then reload the page. Nothing else needs to change.
   An empty url ("") shows as a dashed "Link coming soon" slot.
--------------------------------------------------------------------------- */
window.CONTENT = {

  // The picture behind the page. Easiest way to change it: replace docs/background.jpg with your own
  // file of the same name (about 2560 x 1440). Or put another file in docs/ and write its name here.
  background: {
    image: "background.jpg",
    position: "center",   // which part stays visible: "center", "top", "left bottom", "30% 60%"
    whiten: 0,            // 0 = the picture as it is, 0.5 = half faded to white, 1 = plain white
    blur: 0,              // softness in pixels, for example 6
  },

  // How the page looks above the picture. Any hex colour works.
  look: {
    sheet: "#dfe3e1",     // the page itself; darker = calmer, for example "#d2d7d4"
    yellow: "#f6ff00",    // glitch colour 1
    green: "#00ff55",     // glitch colour 2
    textGlitch: 200,      // how long the words in a button glitch, in milliseconds
    borderGlitch: 1,      // how often the outer borders glitch: 0 = never, 1 = normal, 2 = twice as often
  },

  // The afterimages that follow the mouse. Their colour runs through the list below as the mouse moves.
  // When the mouse stops, the colour goes back to the first one.
  // At the last colour the whole page turns red for a moment, then it all starts again.
  cursorTrail: {
    on: true,             // false switches the trail and the red filter off (readers can also do it under the gear)
    life: 500,            // how long each afterimage lives, in milliseconds (1000 = one second)
    overlap: 0.5,         // how much of each afterimage the next one covers: 0.5 = half
    opacity: 1,           // 0 = invisible, 1 = solid
    colors: ["#00e0c6", "#1f6bff", "#9a2bff", "#ff8a00", "#ff1430"],  // teal, blue, purple, orange, red
    distance: 8000,       // how far the mouse travels, in pixels, from the first colour to the last
    rest: 150,            // a pause this long, in milliseconds, counts as a stop and resets the colour
    danger: 1000,         // how long the red filter stays, in milliseconds; 0 = no red filter
  },

  // The project's own links. The first two also feed the buttons at the top of the page.
  links: [
    { name: "Paper", note: "Full benchmark report (PDF)", url: "https://github.com/TsukishioKuusa/Telekinetic/blob/main/paper/main.pdf" },
    { name: "Code", note: "Everything on this page, on GitHub", url: "https://github.com/TsukishioKuusa/Telekinetic" },
    { name: "Demo video", note: "The arm and the headband together", url: "" },
    { name: "Slides", note: "Talk or course presentation", url: "" },
  ],

  // Papers, software and datasets this project builds on.
  related: [
    { kind: "Decoder", title: "EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces", by: "Lawhern et al., J. Neural Eng., 2018", url: "https://doi.org/10.1088/1741-2552/aace8c" },
    { kind: "Decoder", title: "Universal Brain", by: "Meta Platforms, software and pretrained weights (CC BY-NC 4.0)", url: "https://github.com/facebookresearch/universal-brain" },
    { kind: "Decoder", title: "Deep learning with convolutional neural networks for EEG decoding and visualization", by: "Schirrmeister et al., Hum. Brain Mapp., 2017", url: "https://doi.org/10.1002/hbm.23730" },
    { kind: "Dataset", title: "HEROIC: a platform for remote collection of EEG data using consumer-grade brain wearables", by: "Sugden et al., BMC Bioinformatics, 2024 (dataset A)", url: "https://doi.org/10.1186/s12859-024-05865-9" },
    { kind: "Dataset", title: "EEG dataset of consumer- and research-grade systems", by: "Lee et al., Sci. Data, 2026 (dataset B)", url: "https://doi.org/10.1038/s41597-026-06962-5" },
    { kind: "Background", title: "Choosing MUSE: validation of a low-cost, portable EEG system for ERP research", by: "Krigolson et al., Front. Neurosci., 2017", url: "https://doi.org/10.3389/fnins.2017.00109" },
    { kind: "Background", title: "EEG differences between eyes-closed and eyes-open resting conditions", by: "Barry et al., Clin. Neurophysiol., 2007", url: "https://doi.org/10.1016/j.clinph.2007.07.028" },
    { kind: "Your pick", title: "Add another related work here", by: "Edit docs/content.js", url: "" },
  ],

  // One entry per person. Copy a whole { ... } block to add someone.
  // photo:   put a square picture in docs/team/ and write "team/name.jpg". Without one, a pattern is drawn.
  // badge:   "diamond" puts a small diamond in the bottom right corner of the avatar. Leave it out for none.
  // sparkle: true gives the avatar and the details box a flowing rainbow border and twinkling stars.
  // rank:    a picture in docs/ to pin on the top left corner of the avatar. immortal.png is the Dota 2 Immortal badge (Valve's artwork).
  //          Up to four pictures work too, one per corner: ["a.png", "b.png"] (top left, top right, bottom left, bottom right).
  //          The pictures in docs/ranks/ are Riot Games' artwork (League of Legends and Valorant).
  // fireworks: true sets off fireworks across the whole screen each time the avatar is clicked.
  // bigName: true shows the name across the whole screen with a glitch each time the avatar is clicked.
  // glitchSound: true plays a burst of electric static, timed to bigName, each time the avatar is clicked.
  // details: add, rename, reorder or delete headings freely. Three kinds of value work:
  //            "some text"                     a paragraph
  //            ["first thing", "second thing"]  a list
  //            { GitHub: "https://..." }        links (an email address works too)
  //          Anything left empty shows as "To be added".
  // "What I did" is drafted from the Git history. Please check and correct it.
  team: [
    {
      name: "Nguyen Huong Giang", photo: "", role: "Data Analyst",
      details: {
        "About me": "Every time I press Enter, I cross my fingers and pray to the RNG god.",
        "What I did": ["Designed and proposed the two-key pipeline and models","Compared offline models","Offline two-key benchmark on public Muse 2 data", "Conducted experiment and test on team's recordings data", "Wrote and verified the paper", "Designed the recording guide for data recording","Searched for public datasets and references"],
        "Find me": { GitHub: "https://github.com/NguyenHuongGiang1610", Email: "9thich@gmail.com", Roblox: "https://www.roblox.com/users/885384757/profile"},
      },
    },
    {
      name: "Anatralmao", photo: "", role: "Robotics Specialist",
      details: {
        "About me": "Saburo Arasaka wannabe",
        "What I did": ["Two-key arm control and headband reconnection", "Raspberry Pi arm server and its safety stops", "Volunteer recordings P01 to P04"],
        "Find me": { GitHub: "https://github.com/Anatralmao", Email: "vietha4327@gmail.com" },
      },
    },
    {
      name: "TsukishioKuusa", photo: "", role: "Project Coordinator",
      details: {
        "About me": "Fan of everything, likes everything, can't do everything",
        "What I did": ["Made sure everyone is on the same page", "Controlled the progress of each member", "First replay prototype from EEG to arm", "First implementation of Universal Brain in the pipeline"],
        "Find me": { GitHub: "https://github.com/TsukishioKuusa", Email: "tungtran2237@gmail.com" },
      },
    },
    {
      name: "biay3x", photo: "", role: "Model Optimisation Specialist",
      details: {
        "About me": "I'm a student interested in machine learning, applied mathematics, and signal processing. Third-place winner at the Northern Vietnam AI Olympiad.",
        "What I did": ["Set up real-time EEG data acquisition from Muse 2 using Muse-LSL and reduced recording script latency",
  "Implemented noise reduction and signal filtering to reject false responses"],
        "Find me": { GitHub: "https://github.com/biay3x", Email: "" },
      },
    },
    {
      name: "Trần Công Minh", photo: "", role: "Sponsor & Mentor & Teacher", badge: "diamond", sparkle: true, rank: ["immortal.png", "ranks/thong-thao-7.png", "ranks/thach-dau.png", "ranks/radiant.png"], fireworks: true, bigName: true, glitchSound: true,
      details: {
        "About me": "TOAT, GOAT",
        "What I did": ["Bought crucial hardware equipment", "Suggested Universal Brain model", "Helped raise ideas among the students"],
        "Find me": { GitHub: "https://github.com/minhtcai", Email: "" },
      },
    },
  ],
};
