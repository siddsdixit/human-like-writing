import json

text = """Build backwards from the pain
Tim and I were in a Jeep on safari with other operators from our customer advisory board. He runs a restaurant and coffee multi-concept chain. Limited-time offers were wrecking his forecasts.
I asked the question that opened the rest of the day. Tell me more, Tim, what's your starting point for a forecast?
Similar items in the past, he said.
Similar turned out to be a mess. A sourcing expert might treat a pumpkin latte as the reference for a cupcake. Cross-category "similar" sounds reasonable until you live with the miss. Trends mattered. Store traffic mattered. Homecoming weekends. Weather. The forecasts landed off the mark a lot.
I was wearing Meta glasses. Tim said why not. That night in the hotel I dropped the recording into Harvey, our agentic software delivery factory, and went to bed. Tens of agents looped overnight through product manager, architect, development manager, developer, QA, and deployment engineer. By morning there was a web-accessible link you could click.
Tim was super surprised, then elated. We presented it jointly in the room the next day. Everyone listened. A field sentence had become a clickable prototype overnight. The room shifted from polite CAB theater into a working session on his actual starting point. Follow-on talks with his forecasting team went deeper on what "similar" meant once you forced that starting point into the open. The product started as Badass Forecasting and became Brand Aware Forecasting, BADF for short. That demo was Q1 2026. It still felt like a new way of building.
We deprioritized BADF. The overnight link worked. We did not find enough other customers with that exact problem at that time, and other pressing problems jumped the queue. Parked for demand. Not fully dead. An honest overnight demo earns another conversation. Shipping still needs demand behind it.
Ken was the other half of the same loop, with a different ending.
Day-two dinner. I wanted to invent for him. I had ideas lined up, payments among them. He stopped me cold. Inventory was the problem I should have been hearing.
He runs tens of thousands of end units across airports, campuses, hospitals, and sites like them. Counts take a day or two. Temp and untrained staff do the walking. He was already thinking shelf cameras and computer vision as the obvious fix.
At a later dinner I showed him a visual prototype on my phone. He was floored. Maximum innovation, he said. Years and years ahead of what he expected. Easy to fund from a phone screen. Harder once you walk the freezer.
Then we went to a site. My jaw dropped at the brown carton boxes. Breaded chicken breast sat inside cardboard. Cameras aimed at "shelves" see cardboard. The product is invisible. The inspection envelope the lab promised does not survive the freezer aisle.
They were not counting pieces. Someone said it looks like half a box of breaded chicken breast. Voice landed immediately. One person calling from the freezer what he was seeing. Another punching numbers. The product was that workflow without the second person. The app already knows shipments and store context. A spoken estimate triangulates to pounds and reorder. Half a carton is about three pounds. Need twenty, order about seventeen.
That product is live. Tens of end units now. The goal is thousands.
Two operators. Same method. Different outcomes after honest falsification.
Field conversation first. Overnight factory second. Floor third. Then decide. Tim's overnight link was real and still got parked when demand for that exact problem was thin. Ken's camera wow failed in front of a brown carton, and the voice workflow already happening in the freezer became the ship. Park for demand. Pivot when the floor falsifies the cute idea. Ship what operators already mean with their mouths and their hands.
Bessemer would call the CAB dinners design-partner work. Enthusiasm is cheap. Willingness to live with the product when other problems are louder is the real filter. The floor is still the gate.
The work happens at dinner tables and in freezers. Harvey turns a recording into something you can click the next morning. The floor decides what stays.
Build backwards from the pain. Park what demand will not carry. Ship what survives the floor."""

with open("user_piece_input.json", "w") as f:
    json.dump({"text": text}, f, indent=2)
print("chars:", len(text))
