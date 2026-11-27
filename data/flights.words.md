# Words for flights.csv

Every flight that left New York (JFK, LaGuardia, Newark) in 2013, with the weather at the airport that hour.
One row is one flight.

## Rows

- flights, flight, departures, trips

## Columns

- date: date, day, flight date | unit: | label: date
- month: month, months | unit: | label: month
- weekday: weekday, weekdays, day of week, day of the week, the week, across the week, during the week | unit: | label: day of week
- hour: hour, hours, hour of day, time of day, departure hour | unit: | label: hour of day
- airline: airline, airlines, carrier, carriers | unit: | label: airline
- origin: origin, origins, airport, airports, nyc airport, departure airport | unit: | label: NYC airport
- dest: destination, destinations, dest, arrival airport, where they fly | unit: | label: destination
- dep_delay: departure delay, departure delays, dep delay, delay leaving, late departure, leave late, leave later, depart late, departing late | unit: min | label: departure delay
- arr_delay: arrival delay, arrival delays, arr delay, delay arriving | unit: min | label: arrival delay
- late: late, later, being late, late flights, arrive late, arrived late, late arrival, late arrivals, on time | unit: % | label: late (arrived 15+ min late)
- distance: distance, miles, how far, flight length | unit: mi | label: distance
- air_time: air time, flight time, time in the air, duration | unit: min | label: air time
- temp: temperature, temp, heat, cold | unit: F | label: temperature
- wind_speed: wind, wind speed, windy | unit: mph | label: wind speed
- precip: rain, raining, rainy, precipitation, precip, snow | unit: in | label: precipitation
- visib: visibility, fog, foggy | unit: mi | label: visibility

## Ambiguous

- delay, delays, delayed, lateness: dep_delay, arr_delay

## Values

- origin: JFK = jfk, kennedy | LGA = lga, laguardia, la guardia | EWR = ewr, newark
- airline: United Airlines = united, ua | JetBlue Airways = jetblue, b6 | Delta Airlines = delta, dl | American Airlines = american, aa | ExpressJet Airlines = expressjet, ev | Envoy Air = envoy, mq | US Airways = us airways | Endeavor Air = endeavor | Southwest Airlines = southwest | Virgin America = virgin | AirTran Airways = airtran | Alaska Airlines = alaska | Frontier Airlines = frontier | Mesa Airlines = mesa | Hawaiian Airlines = hawaiian | SkyWest Airlines = skywest
- dest: LAX = lax, los angeles | SFO = sfo, san francisco | ORD = ord, chicago, o'hare | ATL = atl, atlanta | BOS = bos, boston | MIA = mia, miami | MCO = mco, orlando | DFW = dfw, dallas | DEN = den, denver | SEA = sea, seattle | LAS = las, vegas, las vegas | DCA = dca, reagan | IAD = iad, dulles | HNL = hnl, honolulu
- month: 1 = january, jan | 2 = february, feb | 3 = march, mar | 4 = april, apr | 5 = may | 6 = june, jun | 7 = july, jul | 8 = august, aug | 9 = september, sep, sept | 10 = october, oct | 11 = november, nov | 12 = december, dec
- weekday: Monday = monday, mondays | Tuesday = tuesday, tuesdays | Wednesday = wednesday, wednesdays | Thursday = thursday, thursdays | Friday = friday, fridays | Saturday = saturday, saturdays | Sunday = sunday, sundays

## Outcomes

- dep_delay, arr_delay, late, air_time

## Order

- weekday: Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday

## Try

- average departure delay by airline
- now only for JFK
- how has the delay changed over the year
- average departure delay by hour and month
- is united worse than others at arriving late
- relationship between distance and air time
- what predicts a flight being late
- top 10 destinations by number of flights
