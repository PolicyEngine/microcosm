The US national base now takes farm rent (`farm_rent_income`) off tax-file
copies until the share of them that has it is down to the share of the tax
file's returns, separately for gains and losses. The order is seeded and
doesn't look at the amounts. The average gain and the average loss are then set
to the tax file's, as before. `rental_income` doesn't change. The
`survey_rental_map` record moves to schema version 2 and reports farm rent's
shares.
